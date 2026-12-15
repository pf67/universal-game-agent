"""Bridge and runner executing the AIRI Pokemon Agent (v103) inside the A/B benchmark suite."""

from __future__ import annotations

import base64
import hashlib
import json
import secrets
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Sequence

import httpx

from flywheel.benchmark.runner import (
    DEFAULT_BENCHMARK_ROOT,
    EFFECTIVE_DIFF_THRESHOLD,
    _compute_metrics_from_steps,
    _export_benchmark_dashboard,
    _percentile,
    _sanitize_run_id,
)
from flywheel.benchmark.vbam_env import GBA_FPS, win_to_wsl_path
from flywheel.config import FlywheelConfig
from flywheel.db import utc_now_iso
from flywheel.image_utils import compute_screen_diff

DEFAULT_AIRI_REPO_LINUX = "/home/user/pokemon-agent-runtime/gameplay-mtmoon-l5-v103-20261205"
DEFAULT_NODE_BIN_LINUX = (
    "/mnt/g/AI/pokemon-agent-demo-runtime/.codex-artifacts/"
    "automatic-supply-validation-20261115/runtime-bin"
)
DEFAULT_OCR_PY_LINUX = "/home/user/pokemon-agent-runtime/ocr-venv/bin/python"
DEFAULT_BRIDGE_SCRIPT_LINUX = (
    "/mnt/g/AI/pokemon-agent-demo-runtime/.codex-artifacts/"
    "mtmoon-cerulean-l5-v103-20261205/wsl-local-model-bridge.mjs"
)


def wsl_to_win_path(path: Path | str, wsl_distro: str = "Ubuntu-24.04") -> Path:
    """Resolve a WSL Linux path (including /mnt/x/... or /home/...) to a readable Windows Path."""
    raw = str(path).strip()
    if raw.startswith("/mnt/") and len(raw) >= 7 and raw[6] == "/":
        drive = raw[5].upper()
        rest = raw[7:].replace("/", "\\")
        return Path(f"{drive}:\\{rest}")
    if raw.startswith("/"):
        return Path(f"\\\\wsl.localhost\\{wsl_distro}" + raw.replace("/", "\\"))
    return Path(raw)


def _find_free_local_port(start: int = 18330, end: int = 18390) -> int:
    for port in range(start, end):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            if sock.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return start


class WslLocalModelBridge:
    """Stdio-framed HTTP proxy bridging WSL requests on localhost to Windows upstream :18080."""

    def __init__(
        self,
        *,
        upstream_base: str = "http://127.0.0.1:18080",
        wsl_distro: str = "Ubuntu-24.04",
        node_bin_linux: str = DEFAULT_NODE_BIN_LINUX,
        bridge_script_linux: str = DEFAULT_BRIDGE_SCRIPT_LINUX,
        bridge_port: int | None = None,
        timeout_seconds: float = 150.0,
    ) -> None:
        self.upstream_base = upstream_base.rstrip("/")
        self.wsl_distro = wsl_distro
        self.node_bin_linux = node_bin_linux
        self.bridge_script_linux = bridge_script_linux
        self.bridge_port = bridge_port or _find_free_local_port()
        self.timeout_seconds = float(timeout_seconds)
        self.token = secrets.token_hex(24)

        self._proc: subprocess.Popen[str] | None = None
        self._write_lock = threading.Lock()
        self._closed = False
        self._latencies_ms: list[float] = []
        self._client = httpx.Client(timeout=self.timeout_seconds)

    def __enter__(self) -> "WslLocalModelBridge":
        self.start()
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()

    def pop_latencies_ms(self) -> list[float]:
        items = list(self._latencies_ms)
        self._latencies_ms.clear()
        return items

    def start(self) -> None:
        if self._proc is not None:
            return
        cmd = [
            "wsl.exe",
            "-d",
            self.wsl_distro,
            "--exec",
            f"{self.node_bin_linux}/node",
            self.bridge_script_linux,
            str(self.bridge_port),
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        ready_event = threading.Event()
        err_lines: list[str] = []

        def pump_stderr() -> None:
            assert self._proc is not None and self._proc.stderr is not None
            for line in iter(self._proc.stderr.readline, ""):
                clean = line.rstrip("\r\n")
                if f"LOCAL_BRIDGE_READY {self.bridge_port}" in clean:
                    ready_event.set()
                elif clean:
                    err_lines.append(clean)

        def pump_stdout() -> None:
            assert self._proc is not None and self._proc.stdout is not None
            for line in iter(self._proc.stdout.readline, ""):
                raw = line.strip()
                if not raw:
                    continue
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                threading.Thread(target=self._forward, args=(msg,), daemon=True).start()

        threading.Thread(target=pump_stderr, daemon=True).start()
        threading.Thread(target=pump_stdout, daemon=True).start()

        if not ready_event.wait(timeout=20.0):
            tail = "\n".join(err_lines[-10:])
            self.close()
            raise RuntimeError(f"WSL model bridge failed to become ready on {self.bridge_port}: {tail}")

    def _send_reply(self, payload: dict[str, Any]) -> None:
        if self._closed or self._proc is None or self._proc.stdin is None:
            return
        with self._write_lock:
            if not self._closed and self._proc.stdin is not None:
                self._proc.stdin.write(json.dumps(payload) + "\n")
                self._proc.stdin.flush()

    def _forward(self, msg: dict[str, Any]) -> None:
        if msg.get("auth") != f"Bearer {self.token}":
            self._send_reply(
                {
                    "id": msg["id"],
                    "status": 401,
                    "contentType": "application/json",
                    "bodyB64": base64.b64encode(b'{"error":"Unauthorized bridge token"}').decode("ascii"),
                }
            )
            return

        target_url = f"{self.upstream_base}{msg.get('path', '/')}"
        method = str(msg.get("method") or "GET").upper()
        body_b64 = str(msg.get("bodyB64") or "")
        body_bytes = None if method in ("GET", "HEAD") or not body_b64 else base64.b64decode(body_b64)
        headers: dict[str, str] = {}
        if msg.get("contentType"):
            headers["Content-Type"] = str(msg["contentType"])

        started = time.perf_counter()
        last_exc: Exception | None = None
        for attempt in range(4):
            try:
                resp = self._client.request(method, target_url, headers=headers, content=body_bytes)
                if resp.status_code in (408, 502, 503, 504) and attempt < 3:
                    time.sleep(min(1.5 * (attempt + 1), 4.0))
                    continue
                self._latencies_ms.append(round((time.perf_counter() - started) * 1000.0, 2))
                self._send_reply(
                    {
                        "id": msg["id"],
                        "status": resp.status_code,
                        "contentType": resp.headers.get("content-type", "application/json"),
                        "bodyB64": base64.b64encode(resp.content).decode("ascii"),
                    }
                )
                return
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt < 3:
                    time.sleep(min(1.5 * (attempt + 1), 4.0))
        self._send_reply({"id": msg["id"], "error": f"{type(last_exc).__name__}: {last_exc}"})

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._client.close()
        except Exception:  # noqa: BLE001
            pass
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            try:
                if stream is not None:
                    stream.close()
            except OSError:
                pass
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=3.0)


class WslOcrServer:
    """Manages the AIRI Pokemon RapidOCR HTTP server inside WSL (`tools/ocr/server.py`)."""

    def __init__(
        self,
        *,
        port: int = 18086,
        wsl_distro: str = "Ubuntu-24.04",
        repo_linux: str = DEFAULT_AIRI_REPO_LINUX,
        python_linux: str = DEFAULT_OCR_PY_LINUX,
    ) -> None:
        self.port = int(port)
        self.wsl_distro = wsl_distro
        self.repo_linux = repo_linux
        self.python_linux = python_linux
        self._proc: subprocess.Popen[str] | None = None
        self._owned = False

    def __enter__(self) -> "WslOcrServer":
        self.start()
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()

    def _is_healthy(self) -> bool:
        probe = subprocess.run(
            [
                "wsl.exe",
                "-d",
                self.wsl_distro,
                "--exec",
                "curl",
                "-fsS",
                f"http://127.0.0.1:{self.port}/health",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if probe.returncode != 0 or not probe.stdout.strip():
            return False
        try:
            payload = json.loads(probe.stdout)
            return bool(payload.get("ok") and payload.get("ready"))
        except json.JSONDecodeError:
            return False

    def start(self) -> None:
        if self._is_healthy():
            self._owned = False
            return
        self._proc = subprocess.Popen(
            [
                "wsl.exe",
                "-d",
                self.wsl_distro,
                "--cd",
                self.repo_linux,
                "--exec",
                self.python_linux,
                "tools/ocr/server.py",
                "--port",
                str(self.port),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        self._owned = True
        deadline = time.monotonic() + 45.0
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                err = self._proc.stderr.read() if self._proc.stderr else ""
                raise RuntimeError(f"WSL OCR server exited prematurely ({self._proc.returncode}): {err[:400]}")
            if self._is_healthy():
                return
            time.sleep(0.8)
        self.close()
        raise TimeoutError(f"WSL OCR server failed to start on port {self.port}")

    def close(self) -> None:
        if not self._owned or self._proc is None:
            return
        proc = self._proc
        self._proc = None
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=3.0)
        try:
            if proc.stderr is not None:
                proc.stderr.close()
        except OSError:
            pass
        subprocess.run(
            ["wsl.exe", "-d", self.wsl_distro, "--exec", "fuser", "-k", f"{self.port}/tcp"],
            capture_output=True,
            timeout=5,
        )


def build_airi_scenario_spec(
    scenario: dict[str, Any],
    max_inputs_override: int | None = None,
) -> tuple[str, dict[str, Any], int]:
    """Return `(mode, spec_dict, max_inputs)` tailored cleanly to each deterministic A/B scenario."""
    sid = str(scenario["scenario_id"])
    if sid == "T3_wild_battle_combat":
        limit = int(max_inputs_override or 35)
        spec = {
            "id": "ab-t3-wild-battle",
            "kind": "battle",
            "policy": {
                "mode": "fight",
                "maxTurns": 25,
                "maxBattles": 1,
                "switchHpRatio": 0.3,
                "escapeWild": False,
            },
        }
        return "battle", spec, limit

    if sid == "T1_overworld_center_entry":
        budget = int(max_inputs_override or 36)
        spec = {
            "schemaVersion": 1,
            "taskId": "ab-t1-center-entry",
            "gameId": "pokemon",
            "originName": "4号道路",
            "objective": "use-service-return",
            "exits": [],
            "totalInputs": budget,
            "modelCalls": 160,
            "modelTokens": 450000,
            "neighborSteps": 0,
            "investigateObjects": True,
            "service": {
                "kind": "healing",
                "inputAllowance": max(10, budget - 8),
                "execution": {"id": "ab-t1-heal", "kind": "heal_party"},
            },
        }
        return "regional", spec, budget

    if sid == "T2_indoor_heal_navigation":
        budget = int(max_inputs_override or 40)
        spec = {
            "schemaVersion": 1,
            "taskId": "ab-t2-indoor-heal",
            "gameId": "pokemon",
            "originName": "宝可梦中心",
            "objective": "use-service-return",
            "exits": [],
            "totalInputs": budget,
            "modelCalls": 160,
            "modelTokens": 450000,
            "neighborSteps": 0,
            "investigateObjects": True,
            "service": {
                "kind": "healing",
                "inputAllowance": max(10, budget - 8),
                "execution": {"id": "ab-t2-heal", "kind": "heal_party"},
            },
        }
        return "regional", spec, budget

    budget = int(max_inputs_override or 30)
    spec = {
        "schemaVersion": 1,
        "taskId": "ab-t4-forest-item",
        "gameId": "pokemon",
        "originName": "常磐森林",
        "objective": "survey-return",
        "exits": [],
        "surveySteps": min(20, max(6, budget - 8)),
        "totalInputs": budget,
        "modelCalls": 140,
        "modelTokens": 400000,
        "neighborSteps": 1,
        "investigateObjects": True,
        "registerUnmatchedRegion": True,
    }
    return "regional", spec, budget


def _summarize_model_response(row: dict[str, Any]) -> tuple[str, str]:
    """Return `(purpose_tag, concise_summary)` for one AIRI model-responses.jsonl entry."""
    purpose = str(row.get("purpose") or "perception")
    raw_text = str(row.get("text") or "").strip()
    preview = " ".join(raw_text.split())[:180]
    return purpose, preview


def parse_airi_run_to_steps(
    *,
    scenario_id: str,
    run_dir: Path,
    agent_dir: Path,
    wall_seconds: float,
    bridge_latencies_ms: Sequence[float] = (),
    wsl_distro: str = "Ubuntu-24.04",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Parse AIRI agent `host-events.jsonl` and `model-responses.jsonl` into canonical benchmark steps."""
    host_events_path = agent_dir / "runtime" / "host-events.jsonl"
    responses_path = agent_dir / "model-responses.jsonl"

    model_rows: list[dict[str, Any]] = []
    if responses_path.is_file():
        for line in responses_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.strip():
                try:
                    model_rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass

    captures: list[dict[str, Any]] = []
    actions: list[dict[str, Any]] = []
    pending_req: dict[str, Any] | None = None

    if host_events_path.is_file():
        for line in host_events_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            ev = entry.get("event")
            if not isinstance(ev, dict):
                continue
            kind = ev.get("kind")
            if kind == "capture":
                cap = ev.get("capture") or {}
                img_win = wsl_to_win_path(cap.get("imageRef", ""), wsl_distro=wsl_distro)
                captures.append(
                    {
                        "index": len(captures),
                        "path": img_win,
                        "frameNumber": int(ev.get("frameNumber") or 0),
                    }
                )
            elif kind == "input_requested":
                pending_req = ev
            elif kind == "input_completed":
                actions.append({"req": pending_req or {}, "done": ev, "capture_pos": len(captures)})
                pending_req = None

    local_frames_dir = agent_dir.parent / "frames"
    local_frames_dir.mkdir(parents=True, exist_ok=True)

    def materialize_frame(src: Path, name: str) -> Path:
        dst = local_frames_dir / name
        if not dst.is_file():
            shutil.copy2(src, dst)
        return dst

    if not captures or not actions:
        initial_png = materialize_frame(captures[0]["path"], "step_0000.png") if captures else None
        init_sha = hashlib.sha256(initial_png.read_bytes()).hexdigest() if initial_png else ""
        metrics = _compute_metrics_from_steps([], initial_sha256=init_sha, wall_seconds=wall_seconds)
        metrics["model_calls"] = len(model_rows)
        if bridge_latencies_ms:
            metrics["latency_mean_ms"] = round(sum(bridge_latencies_ms) / len(bridge_latencies_ms), 2)
            metrics["latency_p50_ms"] = round(_percentile(bridge_latencies_ms, 50.0), 2)
            metrics["latency_p95_ms"] = round(_percentile(bridge_latencies_ms, 95.0), 2)
        return [], [], metrics

    initial_png = materialize_frame(captures[0]["path"], "step_0000.png")
    initial_sha = hashlib.sha256(initial_png.read_bytes()).hexdigest()

    latencies = list(bridge_latencies_ms)
    mean_lat = round(sum(latencies) / len(latencies), 2) if latencies else 0.0
    if not mean_lat and actions:
        mean_lat = round((wall_seconds * 1000.0) / max(1, len(model_rows) or len(actions)), 2)

    steps: list[dict[str, Any]] = []
    dashboard_cases: list[dict[str, Any]] = []
    frames_elapsed = 0
    resp_cursor = 0

    for idx, act in enumerate(actions, 1):
        cap_idx = int(act["capture_pos"])
        before_cap = captures[max(0, cap_idx - 1)]
        after_cap = captures[cap_idx] if cap_idx < len(captures) else captures[-1]

        before_png = materialize_frame(before_cap["path"], f"step_{idx:04d}_before.png")
        after_png = materialize_frame(after_cap["path"], f"step_{idx:04d}_after.png")

        req_input = (act["req"].get("input") or {})
        control = str(req_input.get("control") or "unknown")
        held = int(act["done"].get("heldFrames") or act["req"].get("heldFrames") or 4)
        released = int(act["done"].get("releasedFrames") or act["req"].get("releasedFrames") or 3)
        advanced = max(1, after_cap["frameNumber"] - before_cap["frameNumber"])
        if cap_idx >= len(captures):
            advanced = held + released
        frames_elapsed += advanced

        screen_diff = compute_screen_diff(before_png, after_png)
        diff_from_start = compute_screen_diff(initial_png, after_png)
        after_sha = hashlib.sha256(after_png.read_bytes()).hexdigest()

        thoughts: list[str] = []
        raw_snippets: list[str] = []
        if resp_cursor < len(model_rows):
            take = max(1, len(model_rows) // max(1, len(actions)))
            chunk = model_rows[resp_cursor : resp_cursor + take]
            resp_cursor += len(chunk)
            for row in chunk:
                purpose, preview = _summarize_model_response(row)
                thoughts.append(f"[{purpose}] {preview}")
                raw_snippets.append(preview)

        step_lat = latencies[idx - 1] if (idx - 1) < len(latencies) else mean_lat
        rec = {
            "scenario_id": scenario_id,
            "step_index": idx,
            "frame_before": str(before_png.relative_to(run_dir)),
            "frame_after": str(after_png.relative_to(run_dir)),
            "frames_advanced": advanced,
            "emulated_seconds": round(frames_elapsed / GBA_FPS, 3),
            "raw_output": " | ".join(raw_snippets) or f"control={control} (held={held}, gap={released})",
            "thought": "\n".join(thoughts),
            "action_summary": f"AIRI control={control} (held={held}f, gap={released}f)",
            "parsed_ok": True,
            "parse_mode": "strict",
            "error": None,
            "latency_ms": step_lat,
            "reasoning_emitted": bool(thoughts),
            "is_noop": False,
            "screen_diff": screen_diff,
            "diff_from_start": diff_from_start,
            "effective_change": screen_diff >= EFFECTIVE_DIFF_THRESHOLD,
            "after_sha256": after_sha,
        }
        steps.append(rec)
        dashboard_cases.append(
            {
                **rec,
                "goal": "",
                "frame_before_abs": str(before_png),
                "frame_after_abs": str(after_png),
            }
        )

    metrics = _compute_metrics_from_steps(steps, initial_sha256=initial_sha, wall_seconds=wall_seconds)
    metrics["model_calls"] = len(model_rows)
    if latencies:
        metrics["latency_mean_ms"] = round(sum(latencies) / len(latencies), 2)
        metrics["latency_p50_ms"] = round(_percentile(latencies, 50.0), 2)
        metrics["latency_p95_ms"] = round(_percentile(latencies, 95.0), 2)
    return steps, dashboard_cases, metrics


def run_airi_agent_benchmark(
    *,
    suite: dict[str, Any],
    cfg: FlywheelConfig,
    run_id: str,
    arm_id: str = "airi-qwen4-base",
    model_label: str = "qwen4-35b-a3b",
    api_model: str | None = None,
    upstream_base: str = "http://127.0.0.1:18080",
    scenario_ids: Sequence[str] | None = None,
    out_root: Path | str | None = None,
    max_steps_override: int | None = None,
    scenario_timeout_seconds: float = 300.0,
    export_dashboard: bool = True,
    repo_linux: str = DEFAULT_AIRI_REPO_LINUX,
) -> dict[str, Any]:
    """Run selected benchmark scenarios through the production AIRI Pokemon Agent (v103)."""
    effective_api_model = api_model or model_label
    safe_run_id = _sanitize_run_id(run_id)
    base_root = Path(out_root) if out_root else DEFAULT_BENCHMARK_ROOT
    run_dir = base_root / safe_run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    wsl_distro = str(suite.get("wsl_distro", "Ubuntu-24.04"))
    runner_ts_win = Path(__file__).resolve().with_name("run_airi_scenario.ts")
    runner_ts_wsl = win_to_wsl_path(runner_ts_win)

    selected = list(suite.get("scenarios", []))
    if scenario_ids:
        wanted = {sid.strip() for sid in scenario_ids if sid.strip()}
        selected = [sc for sc in selected if sc["scenario_id"] in wanted]
        if not selected:
            raise ValueError(f"No matching scenarios found for {sorted(wanted)}")

    started_at = utc_now_iso()
    scenario_results: dict[str, Any] = {}
    all_steps: list[dict[str, Any]] = []
    dashboard_cases: list[dict[str, Any]] = []
    total_wall = 0.0
    total_unique_states = 0
    total_model_calls = 0

    with WslOcrServer(wsl_distro=wsl_distro, repo_linux=repo_linux) as ocr, WslLocalModelBridge(
        upstream_base=upstream_base, wsl_distro=wsl_distro
    ) as bridge:
        bridge_url = f"http://127.0.0.1:{bridge.bridge_port}/v1"
        ocr_url = f"http://127.0.0.1:{ocr.port}"

        for sc in selected:
            sid = str(sc["scenario_id"])
            goal = str(sc["goal"])
            sc_dir = run_dir / sid
            agent_dir = sc_dir / "agent"
            map_dir = sc_dir / "maps"
            sc_dir.mkdir(parents=True, exist_ok=True)
            shutil.rmtree(agent_dir, ignore_errors=True)
            bridge.pop_latencies_ms()

            mode, spec, max_inputs = build_airi_scenario_spec(
                sc, max_inputs_override=max_steps_override
            )
            spec_path = sc_dir / "spec.json"
            spec_path.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")

            sc_started = time.perf_counter()
            agent_result: dict[str, Any] = {"status": "error"}
            timed_out = False
            stderr_tail = ""

            linux_cmd = (
                f"export LOCAL_BRIDGE_API_KEY='{bridge.token}'; "
                f"export NODE_OPTIONS='--dns-result-order=ipv4first'; "
                f"export PATH='{DEFAULT_NODE_BIN_LINUX}':\"$PATH\"; "
                f"node --import tsx '{runner_ts_wsl}' "
                f"--repo-root '{repo_linux}' "
                f"--mode '{mode}' "
                f"--spec '{win_to_wsl_path(spec_path)}' "
                f"--rom-path '{win_to_wsl_path(suite['rom_path'])}' "
                f"--state-path '{win_to_wsl_path(sc['state_path'])}' "
                f"--emulator-binary '{suite['vbam_binary']}' "
                f"--output-dir '{win_to_wsl_path(agent_dir)}' "
                f"--map-library '{win_to_wsl_path(map_dir)}' "
                f"--map-ocr-url '{ocr_url}' "
                f"--model-base-url '{bridge_url}' "
                f"--model '{effective_api_model}' "
                f"--api-key-env 'LOCAL_BRIDGE_API_KEY' "
                f"--batch-inputs '{max_inputs}' "
                f"--max-inputs '{max_inputs}'"
            )
            proc = subprocess.Popen(
                ["wsl.exe", "-d", wsl_distro, "--cd", repo_linux, "--exec", "bash", "-lc", linux_cmd],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            try:
                stdout_text, stderr_text = proc.communicate(timeout=scenario_timeout_seconds)
                stderr_tail = stderr_text[-1200:]
            except subprocess.TimeoutExpired:
                timed_out = True
                proc.kill()
                stdout_text, stderr_text = proc.communicate()
                stderr_tail = f"Timeout after {scenario_timeout_seconds}s\n" + stderr_text[-800:]

            sc_wall = time.perf_counter() - sc_started
            total_wall += sc_wall
            bridge_latencies = bridge.pop_latencies_ms()

            for line in stdout_text.splitlines():
                if line.startswith("AIRI_SCENARIO_RESULT "):
                    try:
                        agent_result = json.loads(line[len("AIRI_SCENARIO_RESULT ") :])
                    except json.JSONDecodeError:
                        pass

            if timed_out and agent_result.get("status") == "error":
                agent_result = {"status": "timeout", "failure": stderr_tail[:240]}
            elif proc.returncode not in (0, 2) and agent_result.get("status") == "error":
                agent_result = {"status": "error", "failure": stderr_tail[:240]}

            steps, cases, sc_metrics = parse_airi_run_to_steps(
                scenario_id=sid,
                run_dir=run_dir,
                agent_dir=agent_dir,
                wall_seconds=sc_wall,
                bridge_latencies_ms=bridge_latencies,
                wsl_distro=wsl_distro,
            )
            sc_metrics["task_status"] = agent_result.get("battleOutcome") or agent_result.get("status")
            total_unique_states += sc_metrics["unique_states"]
            total_model_calls += int(sc_metrics.get("model_calls", 0))

            with (sc_dir / "steps.jsonl").open("w", encoding="utf-8") as fout:
                for rec in steps:
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

            for c in cases:
                c["goal"] = goal
            all_steps.extend(steps)
            dashboard_cases.extend(cases)

            scenario_results[sid] = {
                "title": sc.get("title", sid),
                "category": sc.get("category", ""),
                "goal": goal,
                "state_path": sc["state_path"],
                "budget": {"mode": mode, "max_inputs": max_inputs},
                "agent_result": agent_result,
                "metrics": sc_metrics,
            }

    overall = _compute_metrics_from_steps(all_steps, initial_sha256="", wall_seconds=total_wall)
    overall["unique_states"] = total_unique_states
    overall["model_calls"] = total_model_calls
    overall["unique_states_per_sec"] = (
        round(total_unique_states / max(0.1, overall["emulated_seconds"]), 4) if all_steps else 0.0
    )

    summary: dict[str, Any] = {
        "schema_version": 1,
        "run_id": safe_run_id,
        "run_dir": str(run_dir),
        "suite_id": suite.get("suite_id", "pokemon-firered-ab-v1"),
        "arm_id": arm_id,
        "model_label": model_label,
        "started_at": started_at,
        "completed_at": utc_now_iso(),
        "overall": overall,
        "scenarios": scenario_results,
    }
    if export_dashboard:
        summary["dashboard"] = _export_benchmark_dashboard(
            cfg=cfg, summary=summary, all_cases=dashboard_cases
        )
    (run_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary
