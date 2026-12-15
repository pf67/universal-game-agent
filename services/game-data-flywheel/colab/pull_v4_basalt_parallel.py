#!/usr/bin/env python3
"""Resumable multi-threaded HTTP Range puller for G4 V4 `.basalt` via Colab HTTPS `/files`.

Runs in two cooperative modes:
- Default (WSL/Linux): keeps G4 Colab session alive, exports short-lived proxy auth to
  `.colab_pull_auth.json` (0600, never logged), verifies remote prefix SHA-256 when
  resuming without a chunk checkpoint, and drives native Windows Python `--win-pull`.
- `--win-pull` (native Windows): maintains 24 persistent HTTP/1.1 Keep-Alive TLS workers
  pulling 8 MiB `Range` chunks directly from Colab's authenticated `/files/...` endpoint,
  writes safely into `"r+b"` without truncating existing bytes, checkpoints progress every
  10s, and verifies the full SHA-256 on native Windows NTFS.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

SESSION = "g4"
COLAB_BIN = "/home/user/.local/bin/colab"
COLAB_VENV_PY = "/home/user/.local/share/uv/tools/google-colab-cli/bin/python"

EXPORT_DIR = Path("/mnt/g/AI/airi/tmp/game-data-flywheel/v4_exports/run_20261209_141402")
BASALT_PATH = EXPORT_DIR / "Qwen4-35B-A3B-AIRI-V4-NVFP4.basalt"
READY_BASALT_JSON = EXPORT_DIR / "ready_basalt.json"
STATE_JSON = EXPORT_DIR / "autopilot_state.json"
PULL_STATE_JSON = EXPORT_DIR / ".basalt_pull_state.json"
AUTH_JSON = EXPORT_DIR / ".colab_pull_auth.json"
LOG_PATH = Path("/tmp/v4_parallel_pull.log")
MIRROR_LOG_PATH = EXPORT_DIR / "parallel_pull.log"

WIN_PYTHON = "/mnt/c/Users/<USER>/miniconda3/python.exe"
WIN_SCRIPT_PATH = r"C:\Users\<USER>\.gemini\antigravity\brain\<CONVERSATION_ID>\scratch\pull_v4_basalt_parallel.py"
WIN_BASALT_PATH = r"G:\AI\airi\tmp\game-data-flywheel\v4_exports\run_20261209_141402\Qwen4-35B-A3B-AIRI-V4-NVFP4.basalt"
WIN_PULL_STATE_PATH = r"G:\AI\airi\tmp\game-data-flywheel\v4_exports\run_20261209_141402\.basalt_pull_state.json"
WIN_AUTH_PATH = r"G:\AI\airi\tmp\game-data-flywheel\v4_exports\run_20261209_141402\.colab_pull_auth.json"

REMOTE_BASALT_PATH = "content/train_work_qwen4_v4/Qwen4-35B-A3B-AIRI-V4-NVFP4.basalt"
CHUNK_SIZE = 8 * 1024 * 1024  # 8 MiB (7,281,311,744 B = exact 868 chunks)

_LOG_LOCK = threading.Lock()


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    line = f"[{ts}] {msg}"
    with _LOG_LOCK:
        print(line, flush=True)
        try:
            with LOG_PATH.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
            if EXPORT_DIR.is_dir():
                with MIRROR_LOG_PATH.open("a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
        except OSError:
            pass


def build_env() -> dict[str, str]:
    env = os.environ.copy()
    local_bin = os.path.expanduser("~/.local/bin")
    if local_bin not in env.get("PATH", "").split(":"):
        env["PATH"] = f"{local_bin}:{env.get('PATH', '')}"
    return env


def run_colab_exec(script_text: str, *, timeout: int = 120, retries: int = 3) -> str:
    tmp_py = Path(f"/tmp/v4_pull_vm_{os.getpid()}.py")
    tmp_py.write_text(script_text, encoding="utf-8")
    env = build_env()
    try:
        last_err = ""
        for attempt in range(1, retries + 1):
            try:
                proc = subprocess.run(
                    [COLAB_BIN, "exec", "-s", SESSION, "--timeout", str(max(30, timeout - 20)), "-f", str(tmp_py)],
                    env=env,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    errors="replace",
                    timeout=timeout,
                    check=False,
                )
                out = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
                if proc.returncode == 0:
                    return out
                last_err = out.strip()[:400]
            except subprocess.TimeoutExpired:
                last_err = f"timeout={timeout}s"
            log(f"[vm-exec] attempt={attempt}/{retries} failed: {last_err}")
            if attempt < retries:
                time.sleep(5 * attempt)
        raise RuntimeError(f"colab exec failed: {last_err}")
    finally:
        tmp_py.unlink(missing_ok=True)


def run_remote_python(code: str, *, timeout: int = 140) -> str:
    """Run short Python on G4 via `colab ssh -- python3 -c ...`, falling back to `colab exec -f`."""
    env = build_env()
    try:
        proc = subprocess.run(
            [COLAB_BIN, "ssh", "-s", SESSION, "--", "python3", "-c", code],
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=min(90, timeout),
            check=False,
        )
        out = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
        if proc.returncode == 0:
            return out
        log(f"[vm-ssh] rc={proc.returncode}, falling back to colab exec: {out.strip()[:240]}")
    except Exception as exc:  # noqa: BLE001
        log(f"[vm-ssh] fallback to colab exec: {exc}")
    return run_colab_exec(code, timeout=timeout, retries=3)


def export_colab_auth(auth_path: Path) -> str:
    """Read G4 runtime URL + proxy token from colab_cli StateStore into a 0600 JSON file; return hostname only."""
    py_code = (
        "import json; from colab_cli.state import StateStore; "
        f"s = StateStore().get({SESSION!r}); "
        "assert s is not None and s.url and s.token, 'missing g4 session state'; "
        "print(json.dumps({'base_url': s.url.rstrip('/'), 'token': s.token}))"
    )
    proc = subprocess.run(
        [COLAB_VENV_PY, "-c", py_code],
        env=build_env(),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=20,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Failed reading StateStore for {SESSION}: {proc.stderr.strip()[:240]}")
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    base_url = str(payload["base_url"]).rstrip("/")
    token = str(payload["token"])
    if not base_url or not token:
        raise RuntimeError("Empty base_url or token in colab StateStore")
    auth_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = auth_path.with_name(f".{auth_path.name}.tmp")
    tmp.write_text(json.dumps({"base_url": base_url, "token": token}), encoding="utf-8")
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    os.replace(tmp, auth_path)
    try:
        os.chmod(auth_path, 0o600)
    except OSError:
        pass
    return urllib.parse.urlsplit(base_url).hostname or ""


def ensure_small_artifacts(auth_path: Path) -> None:
    """Fetch any missing/empty eval artifacts over Colab `/files`; skip files already saved locally."""
    specs = [
        ("content/train_work_qwen4_v4/eval/eval_error.txt", EXPORT_DIR / "eval" / "eval_error.txt"),
        ("content/train_work_qwen4_v4/eval/qwen4_v4_relay_summary.json", EXPORT_DIR / "eval" / "qwen4_v4_relay_summary.json"),
        ("content/train_work_qwen4_v4/ready_eval.json", EXPORT_DIR / "ready_eval.json"),
        ("content/v4_run.log", EXPORT_DIR / "v4_run.log"),
    ]
    missing = [(r, l) for r, l in specs if not (l.is_file() and l.stat().st_size > 0)]
    if not missing:
        log("[artifact] All 4 eval/log artifacts already present locally; skipping fetch")
        return

    auth = json.loads(auth_path.read_text(encoding="utf-8"))
    base_url = str(auth["base_url"]).rstrip("/")
    token = str(auth["token"])
    parsed = urllib.parse.urlsplit(base_url)
    host = parsed.hostname or ""
    port = parsed.port or 443
    runner = WIN_PYTHON if Path(WIN_PYTHON).is_file() else sys.executable
    fetch_code = (
        "import http.client, json, pathlib, sys, urllib.parse; "
        "auth = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding='utf-8')); "
        "u = urllib.parse.urlsplit(auth['base_url']); "
        "c = http.client.HTTPSConnection(u.hostname, u.port or 443, timeout=25); "
        "q = urllib.parse.quote(auth['token'], safe=''); "
        "rp = urllib.parse.quote(sys.argv[2].lstrip('/'), safe='/'); "
        "c.request('GET', f'/files/{rp}?authuser=0&colab-runtime-proxy-token={q}', headers={'X-Colab-Runtime-Proxy-Token': auth['token'], 'User-Agent': 'airi-v4-pull'}); "
        "r = c.getresponse(); data = r.read(); assert r.status == 200, f'status={r.status}'; "
        "dst = pathlib.Path(sys.argv[3]); dst.parent.mkdir(parents=True, exist_ok=True); dst.write_bytes(data); print(len(data))"
    )
    if runner == sys.executable:
        for rem_p, dst in missing:
            try:
                conn = http.client.HTTPSConnection(host, port, timeout=25)
                q = urllib.parse.quote(token, safe="")
                rp = urllib.parse.quote(rem_p.lstrip("/"), safe="/")
                conn.request(
                    "GET",
                    f"/files/{rp}?authuser=0&colab-runtime-proxy-token={q}",
                    headers={"X-Colab-Runtime-Proxy-Token": token, "User-Agent": "airi-v4-pull"},
                )
                resp = conn.getresponse()
                data = resp.read()
                conn.close()
                if resp.status == 200:
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    tmp = dst.with_name(f".{dst.name}.tmp")
                    tmp.write_bytes(data)
                    os.replace(tmp, dst)
                    log(f"[artifact] Saved {dst.name} ({len(data)} B)")
            except Exception as exc:  # noqa: BLE001
                log(f"[artifact] Warning fetching {dst.name}: {exc}")
    else:
        auth_arg = WIN_AUTH_PATH
        for rem_p, dst in missing:
            win_dst = str(dst).replace("/mnt/g/", "G:\\").replace("/", "\\")
            proc = subprocess.run([runner, "-c", fetch_code, auth_arg, rem_p, win_dst], capture_output=True, text=True, timeout=40, check=False)
            if proc.returncode == 0:
                log(f"[artifact] Saved {dst.name} ({proc.stdout.strip()} B)")
            else:
                log(f"[artifact] Warning fetching {dst.name}: {proc.stderr.strip()[:200]}")


def local_prefix_sha256(path: Path, length: int) -> str:
    h = hashlib.sha256()
    rem = length
    with path.open("rb") as fh:
        while rem > 0:
            blk = fh.read(min(16 << 20, rem))
            if not blk:
                break
            h.update(blk)
            rem -= len(blk)
    return h.hexdigest()


def full_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for blk in iter(lambda: fh.read(16 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def update_autopilot_state(
    state_json_path: Path = STATE_JSON,
    **updates: Any,
) -> None:
    if not state_json_path.is_file():
        return
    try:
        st = json.loads(state_json_path.read_text(encoding="utf-8"))
        pulled = st.setdefault("pulled", {})
        for k, v in updates.items():
            if k in ("basalt_verified", "basalt_path", "basalt_bytes", "basalt_sha256", "eval_pulled"):
                pulled[k] = v
            else:
                st[k] = v
        st["updated_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        tmp = state_json_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, state_json_path)
    except Exception as exc:  # noqa: BLE001
        log(f"[warn] Failed updating autopilot_state.json: {exc}")


def win_pull_main(args: argparse.Namespace) -> int:
    """Native Windows/local worker pulling Range chunks from Colab authenticated `/files` endpoint."""
    auth_file = Path(args.auth_file)
    out_path = Path(args.out)
    state_path = Path(args.state)
    log_path = Path(args.log_file) if args.log_file else None
    autopilot_state_path = Path(args.autopilot_state) if args.autopilot_state else None
    done_sentinel_path = Path(args.done_sentinel) if args.done_sentinel else None
    expected_bytes = int(args.expected_bytes)
    expected_sha = str(args.expected_sha).lower()
    chunk_size = int(args.chunk_size)
    workers = int(args.workers)
    remote_prefix_len = int(args.remote_prefix_len)
    remote_prefix_sha = str(args.remote_prefix_sha).lower().strip()
    remote_path_quoted = urllib.parse.quote(str(args.remote_path).lstrip("/"), safe="/")
    total_chunks = (expected_bytes + chunk_size - 1) // chunk_size

    emit_lock = threading.Lock()
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("", encoding="utf-8")

    def _emit(msg: str) -> None:
        ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        line = f"[{ts}] {msg}"
        with emit_lock:
            print(line, flush=True)
            if log_path is not None:
                try:
                    with log_path.open("a", encoding="utf-8") as lfh:
                        lfh.write(line + "\n")
                except OSError:
                    pass

    auth_lock = threading.Lock()
    auth_state: dict[str, Any] = {"base_url": "", "token": "", "host": "", "port": 443, "loaded_at": 0.0}

    def _reload_auth(force: bool = False) -> tuple[str, int, str]:
        with auth_lock:
            now = time.monotonic()
            if force or not auth_state["token"] or (now - auth_state["loaded_at"]) >= 30.0:
                raw = json.loads(auth_file.read_text(encoding="utf-8"))
                base_url = str(raw["base_url"]).rstrip("/")
                token = str(raw["token"])
                parsed = urllib.parse.urlsplit(base_url)
                auth_state["base_url"] = base_url
                auth_state["token"] = token
                auth_state["host"] = parsed.hostname or ""
                auth_state["port"] = parsed.port or (443 if parsed.scheme == "https" else 80)
                auth_state["loaded_at"] = now
            return str(auth_state["host"]), int(auth_state["port"]), str(auth_state["token"])

    host0, _, _ = _reload_auth(force=True)
    _emit(f"[transport] Direct Colab HTTPS /files 206 Range | host={host0} | workers={workers}")

    completed: set[int] = set()
    if state_path.is_file():
        try:
            ps = json.loads(state_path.read_text(encoding="utf-8"))
            if int(ps.get("expected_bytes", -1)) == expected_bytes:
                old_cs = int(ps.get("chunk_size", -1))
                old_completed = [int(c) for c in ps.get("completed", [])]
                if old_cs == chunk_size:
                    completed = set(c for c in old_completed if 0 <= c < total_chunks)
                    _emit(f"[resume] Loaded {len(completed)}/{total_chunks} chunks from {state_path.name}")
                elif old_cs > 0 and old_cs % chunk_size == 0:
                    ratio = old_cs // chunk_size
                    converted: set[int] = set()
                    for c in old_completed:
                        for sub in range(c * ratio, (c + 1) * ratio):
                            if 0 <= sub < total_chunks and sub * chunk_size < expected_bytes:
                                converted.add(sub)
                    completed = converted
                    tmp_ps = state_path.with_suffix(".json.tmp")
                    tmp_ps.write_text(
                        json.dumps({"expected_bytes": expected_bytes, "chunk_size": chunk_size, "completed": sorted(completed)}),
                        encoding="utf-8",
                    )
                    os.replace(tmp_ps, state_path)
                    done_gib = sum(min(chunk_size, expected_bytes - idx * chunk_size) for idx in completed) / (1 << 30)
                    _emit(
                        f"[resume] Converted {len(old_completed)} chunks ({old_cs // (1 << 20)} MiB) -> "
                        f"{len(completed)}/{total_chunks} chunks ({chunk_size // (1 << 20)} MiB = {done_gib:.2f} GiB preserved!)"
                    )
        except Exception as exc:  # noqa: BLE001
            _emit(f"[resume] Warning reading {state_path.name}: {exc}")
            completed = set()
    elif out_path.is_file() and remote_prefix_len > 0 and remote_prefix_sha:
        n_chunks_ok = remote_prefix_len // chunk_size
        _emit(f"[resume] Hashing local {remote_prefix_len / (1 << 30):.2f} GiB prefix on native NTFS...")
        t_h = time.monotonic()
        loc_sha = local_prefix_sha256(out_path, remote_prefix_len)
        _emit(f"[resume] Local prefix SHA-256 ({remote_prefix_len} B) = {loc_sha[:16]}... in {time.monotonic() - t_h:.1f}s")
        if loc_sha == remote_prefix_sha:
            completed = set(range(n_chunks_ok))
            tmp_ps = state_path.with_suffix(".json.tmp")
            tmp_ps.write_text(
                json.dumps({"expected_bytes": expected_bytes, "chunk_size": chunk_size, "completed": sorted(completed)}),
                encoding="utf-8",
            )
            os.replace(tmp_ps, state_path)
            _emit(f"[resume] PREFIX VERIFIED OK ({n_chunks_ok}/{total_chunks} chunks = {remote_prefix_len / (1 << 30):.2f} GiB preserved!)")
        else:
            _emit(f"[resume] Prefix SHA mismatch (local={loc_sha[:12]} remote={remote_prefix_sha[:12]}); pulling all chunks")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "r+b" if out_path.exists() else "w+b"
    fh = out_path.open(mode)
    try:
        cur_len = out_path.stat().st_size
        if cur_len < expected_bytes:
            fh.seek(expected_bytes - 1)
            fh.write(b"\x00")
            fh.flush()

        pending = [i for i in range(total_chunks) if i not in completed]
        _emit(f"[pull] Starting Keep-Alive Range pull: pending={len(pending)}/{total_chunks} chunks ({chunk_size // (1 << 20)} MiB) | workers={workers}")

        tls_conn = threading.local()
        write_lock = threading.Lock()
        bytes_this_run = 0
        t_start = time.monotonic()
        last_report = t_start

        def _get_conn(host: str, port: int) -> http.client.HTTPSConnection:
            conn = getattr(tls_conn, "conn", None)
            conn_host = getattr(tls_conn, "host", None)
            if conn is None or conn_host != host:
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:  # noqa: BLE001
                        pass
                conn = http.client.HTTPSConnection(host, port, timeout=15)
                conn.connect()
                if conn.sock is not None:
                    conn.sock.settimeout(90)
                tls_conn.conn = conn
                tls_conn.host = host
            return conn

        def _close_conn() -> None:
            conn = getattr(tls_conn, "conn", None)
            if conn is not None:
                try:
                    conn.close()
                except Exception:  # noqa: BLE001
                    pass
                tls_conn.conn = None
                tls_conn.host = None

        def _fetch_chunk(chunk_idx: int) -> tuple[int, int]:
            c_start = chunk_idx * chunk_size
            c_end = min(expected_bytes - 1, c_start + chunk_size - 1)
            expected_len = c_end - c_start + 1
            last_exc: Exception | None = None
            force_auth = False
            for attempt in range(1, 13):
                try:
                    host, port, token = _reload_auth(force=force_auth)
                    force_auth = False
                    conn = _get_conn(host, port)
                    if conn.sock is not None:
                        conn.sock.settimeout(90)
                    tok_q = urllib.parse.quote(token, safe="")
                    req_path = f"/files/{remote_path_quoted}?authuser=0&colab-runtime-proxy-token={tok_q}"
                    conn.request(
                        "GET",
                        req_path,
                        headers={
                            "X-Colab-Runtime-Proxy-Token": token,
                            "Range": f"bytes={c_start}-{c_end}",
                            "Connection": "keep-alive",
                            "User-Agent": "airi-v4-pull",
                        },
                    )
                    resp = conn.getresponse()
                    data = resp.read()
                    conn_hdr = (resp.getheader("Connection") or "").lower()
                    if resp.will_close or conn_hdr == "close":
                        _close_conn()
                    if resp.status in (401, 403):
                        force_auth = True
                        raise RuntimeError(f"Auth status {resp.status}; refreshing auth")
                    if resp.status != 206:
                        raise RuntimeError(f"Expected HTTP 206, got {resp.status}")
                    if len(data) != expected_len:
                        raise RuntimeError(f"Short chunk {chunk_idx}: {len(data)} != {expected_len}")
                    with write_lock:
                        fh.seek(c_start)
                        fh.write(data)
                    return chunk_idx, expected_len
                except Exception as exc:  # noqa: BLE001
                    last_exc = exc
                    _close_conn()
                    if attempt == 1 or attempt % 3 == 0:
                        _emit(f"[chunk-retry] chunk={chunk_idx} attempt={attempt}/12: {exc}")
                    if attempt < 12:
                        time.sleep(min(15, 2 * attempt))
            raise RuntimeError(f"Chunk {chunk_idx} failed after 12 attempts: {last_exc}")

        def _save_state() -> None:
            tmp_ps = state_path.with_suffix(".json.tmp")
            tmp_ps.write_text(
                json.dumps({"expected_bytes": expected_bytes, "chunk_size": chunk_size, "completed": sorted(completed)}),
                encoding="utf-8",
            )
            os.replace(tmp_ps, state_path)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_fetch_chunk, ci) for ci in pending]
            for fut in as_completed(futs):
                ci, clen = fut.result()
                with write_lock:
                    completed.add(ci)
                    bytes_this_run += clen
                    now = time.monotonic()
                    if (now - last_report) >= 10.0 or len(completed) == total_chunks:
                        last_report = now
                        fh.flush()
                        _save_state()
                        done_bytes = sum(
                            min(chunk_size, expected_bytes - idx * chunk_size) for idx in completed
                        )
                        dt = max(0.1, now - t_start)
                        speed_mb = (bytes_this_run / (1024**2)) / dt
                        rem_bytes = max(0, expected_bytes - done_bytes)
                        eta_min = (rem_bytes / (1024**2)) / max(0.05, speed_mb) / 60.0
                        _emit(
                            f"[progress] {len(completed)}/{total_chunks} chunks | "
                            f"{done_bytes / (1 << 30):.2f}/{expected_bytes / (1 << 30):.2f} GiB "
                            f"({done_bytes * 100.0 / expected_bytes:.1f}%) | "
                            f"{speed_mb:.2f} MB/s | ETA {eta_min:.1f}m"
                        )
        with write_lock:
            fh.flush()
            os.fsync(fh.fileno())
    finally:
        fh.close()

    if len(completed) != total_chunks:
        raise RuntimeError(f"Incomplete chunk count: {len(completed)}/{total_chunks}")

    _emit("[verify] Computing full local SHA-256 of Qwen4-35B-A3B-AIRI-V4-NVFP4.basalt on native NTFS...")
    t_v = time.monotonic()
    actual_sha = full_sha256(out_path)
    actual_bytes = out_path.stat().st_size
    if actual_bytes != expected_bytes or actual_sha != expected_sha:
        raise RuntimeError(f"SHA mismatch: bytes={actual_bytes}/{expected_bytes} sha={actual_sha}/{expected_sha}")

    _emit(f"[verify] FULL SHA-256 MATCHED OK: {actual_sha} ({actual_bytes} B) in {time.monotonic() - t_v:.1f}s")
    state_path.unlink(missing_ok=True)
    if autopilot_state_path is not None:
        update_autopilot_state(
            state_json_path=autopilot_state_path,
            basalt_verified=True,
            basalt_path=str(out_path),
            basalt_bytes=actual_bytes,
            basalt_sha256=actual_sha,
            phase="COMPLETED_HOLD_ALIVE",
        )
    if done_sentinel_path is not None:
        done_sentinel_path.write_text("OK\n", encoding="utf-8")
    return 0


def wsl_keepalive_main() -> int:
    """Keep G4 Colab session alive, clean stale remote PIDs, and refresh `.colab_pull_auth.json`."""
    ka_py = Path("/tmp/v4_ka.py")
    ka_py.write_text('print("KA")\n', encoding="utf-8")
    done_sentinel = EXPORT_DIR / ".win_pull_done"
    done_sentinel.unlink(missing_ok=True)
    try:
        host = export_colab_auth(AUTH_JSON)
        log(f"[keepalive] Exported Colab HTTPS proxy auth | host={host}")
        try:
            run_remote_python(
                "import os, signal; from pathlib import Path\n"
                "for pf in (Path('/tmp/v4_range_cf.pid'), Path('/tmp/v4_range_srv.pid')):\n"
                " if pf.is_file():\n"
                "  p=pf.read_text().strip()\n"
                "  if p.isdigit():\n"
                "   try: os.kill(int(p), signal.SIGKILL)\n"
                "   except OSError: pass\n"
                "  pf.unlink(missing_ok=True)\n"
                "print('VM_CLEAN_OK')\n",
                timeout=60,
            )
            log("[keepalive] Cleaned stale remote tunnel processes on G4")
        except Exception as exc:  # noqa: BLE001
            log(f"[keepalive] Remote cleanup note: {exc}")

        env = build_env()
        stop_ka = Path("/tmp/v4_ka.stop")
        noted_done = False
        while not stop_ka.is_file():
            time.sleep(50.0)
            if stop_ka.is_file():
                break
            if done_sentinel.is_file() and not noted_done:
                noted_done = True
                log("[keepalive] Observed .win_pull_done; continuing immortal keepalive until /tmp/v4_ka.stop!")
            try:
                subprocess.run(
                    [COLAB_BIN, "exec", "-s", SESSION, "--timeout", "30", "-f", str(ka_py)],
                    env=env,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    timeout=50,
                    check=False,
                )
                export_colab_auth(AUTH_JSON)
            except Exception as exc:  # noqa: BLE001
                log(f"[keepalive] Warning during refresh: {exc}")
        log("[keepalive] Explicit /tmp/v4_ka.stop detected; exiting cleanly.")
        return 0
    finally:
        ka_py.unlink(missing_ok=True)
        AUTH_JSON.unlink(missing_ok=True)


def main() -> int:
    if LOG_PATH.exists():
        LOG_PATH.unlink()
    if MIRROR_LOG_PATH.exists():
        MIRROR_LOG_PATH.unlink()

    ready = json.loads(READY_BASALT_JSON.read_text(encoding="utf-8"))
    expected_bytes = int(ready["bytes"])
    expected_sha = str(ready["sha256"]).lower()

    ka_py = Path("/tmp/v4_ka.py")
    ka_py.write_text('print("KA")\n', encoding="utf-8")
    stop_ka = threading.Event()

    def _keepalive() -> None:
        env = build_env()
        while not stop_ka.wait(60.0):
            try:
                subprocess.run(
                    [COLAB_BIN, "exec", "-s", SESSION, "--timeout", "30", "-f", str(ka_py)],
                    env=env,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    timeout=50,
                    check=False,
                )
                export_colab_auth(AUTH_JSON)
            except Exception:  # noqa: BLE001
                pass

    ka_thread = threading.Thread(target=_keepalive, daemon=True)
    ka_thread.start()

    try:
        proxy_host = export_colab_auth(AUTH_JSON)
        log(f"[auth] Exported Colab runtime HTTPS proxy auth | host={proxy_host}")

        ensure_small_artifacts(AUTH_JSON)
        update_autopilot_state(eval_pulled=True)

        # Clean up any leftover range server / cloudflared PIDs from earlier attempts, and hash prefix if needed
        remote_prefix_len = 0
        remote_prefix_sha = ""
        n_aligned = 0
        if not PULL_STATE_JSON.is_file() and BASALT_PATH.is_file():
            cur_sz = min(expected_bytes, BASALT_PATH.stat().st_size)
            n_aligned = (cur_sz // CHUNK_SIZE) * CHUNK_SIZE

        cleanup_and_hash = (
            "import hashlib, os, signal; from pathlib import Path\n"
            "for pf in (Path('/tmp/v4_range_cf.pid'), Path('/tmp/v4_range_srv.pid')):\n"
            " if pf.is_file():\n"
            "  p=pf.read_text().strip()\n"
            "  if p.isdigit():\n"
            "   try: os.kill(int(p), signal.SIGKILL)\n"
            "   except OSError: pass\n"
            "  pf.unlink(missing_ok=True)\n"
            f"n={n_aligned}\n"
            "if n > 0:\n"
            " h=hashlib.sha256(); rem=n\n"
            " with open('/content/train_work_qwen4_v4/Qwen4-35B-A3B-AIRI-V4-NVFP4.basalt','rb') as f:\n"
            "  while rem>0:\n"
            "   b=f.read(min(8<<20,rem))\n"
            "   if not b: break\n"
            "   h.update(b); rem-=len(b)\n"
            " print('REM_PREFIX_SHA:' + h.hexdigest())\n"
            "else:\n"
            " print('VM_CLEAN_OK')\n"
        )
        if n_aligned > 0:
            log(f"[resume] Cleaning old VM processes & computing remote {n_aligned / (1 << 30):.2f} GiB prefix SHA-256...")
        vm_out = run_remote_python(cleanup_and_hash, timeout=140)
        if n_aligned > 0:
            m_sha = re.search(r"REM_PREFIX_SHA:([0-9a-f]{64})", vm_out)
            if not m_sha:
                raise RuntimeError(f"Failed computing remote prefix SHA-256: {vm_out[-300:]}")
            remote_prefix_len = n_aligned
            remote_prefix_sha = m_sha.group(1)
            log(f"[resume] Remote prefix SHA-256 ({remote_prefix_len} B) = {remote_prefix_sha[:16]}...")

        runner = WIN_PYTHON if Path(WIN_PYTHON).is_file() else sys.executable
        cmd = [
            runner,
            "-u",
            WIN_SCRIPT_PATH if runner == WIN_PYTHON else __file__,
            "--win-pull",
            "--auth-file",
            WIN_AUTH_PATH if runner == WIN_PYTHON else str(AUTH_JSON),
            "--remote-path",
            REMOTE_BASALT_PATH,
            "--out",
            WIN_BASALT_PATH if runner == WIN_PYTHON else str(BASALT_PATH),
            "--state",
            WIN_PULL_STATE_PATH if runner == WIN_PYTHON else str(PULL_STATE_JSON),
            "--expected-bytes",
            str(expected_bytes),
            "--expected-sha",
            expected_sha,
            "--chunk-size",
            str(CHUNK_SIZE),
            "--workers",
            "24",
            "--remote-prefix-len",
            str(remote_prefix_len),
            "--remote-prefix-sha",
            remote_prefix_sha,
        ]
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            s = line.rstrip("\r\n")
            if s:
                log(s)
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"pull worker exited with rc={rc}")

        update_autopilot_state(
            basalt_verified=True,
            basalt_path=str(BASALT_PATH),
            basalt_bytes=expected_bytes,
            basalt_sha256=expected_sha,
            phase="COMPLETED_HOLD_ALIVE",
        )
        return 0
    finally:
        stop_ka.set()
        ka_py.unlink(missing_ok=True)
        AUTH_JSON.unlink(missing_ok=True)


if __name__ == "__main__":
    if "--wsl-keepalive" in sys.argv[1:]:
        raise SystemExit(wsl_keepalive_main())
    if "--win-pull" in sys.argv[1:]:
        p = argparse.ArgumentParser()
        p.add_argument("--win-pull", action="store_true")
        p.add_argument("--auth-file", required=True)
        p.add_argument("--remote-path", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--state", required=True)
        p.add_argument("--expected-bytes", type=int, required=True)
        p.add_argument("--expected-sha", required=True)
        p.add_argument("--chunk-size", type=int, required=True)
        p.add_argument("--workers", type=int, default=24)
        p.add_argument("--remote-prefix-len", type=int, default=0)
        p.add_argument("--remote-prefix-sha", default="")
        p.add_argument("--log-file", default="")
        p.add_argument("--autopilot-state", default="")
        p.add_argument("--done-sentinel", default="")
        raise SystemExit(win_pull_main(p.parse_args()))
    raise SystemExit(main())
