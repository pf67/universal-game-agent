#!/usr/bin/env python3
"""Safe wrapper around google-colab-cli for P0-G4-3 immunity.

Prevents colab_cli from:
1. Treating UUID / transport strings containing "404" or "401" as terminal
   session death (bare substring matching in colab_cli.utils.is_terminal_error).
2. Auto-pruning ~/.config/colab-cli/sessions.json on a single failed exec RPC.
3. Losing track of a live server VM when local sessions.json is missing/stale:
   provides `--safe-mode backup-session` and `--safe-mode check-and-rebind`.

Never mutates any files inside google-colab-cli's site-packages; all patches
are applied strictly in memory in the spawned Python process.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence


def safe_get_status_code(err: BaseException | None) -> int | None:
    """Extract an explicit integer HTTP status code from an exception chain.

    Inspects `response.status_code` and `status_code` across `err`, `__cause__`,
    and `__context__` with cycle detection. Never guesses status codes from
    exception message text.
    """
    visited: set[int] = set()
    cur: BaseException | None = err
    while cur is not None and id(cur) not in visited:
        visited.add(id(cur))
        resp = getattr(cur, "response", None)
        if resp is not None:
            code = getattr(resp, "status_code", None)
            if isinstance(code, int) and not isinstance(code, bool):
                return code
        code = getattr(cur, "status_code", None)
        if isinstance(code, int) and not isinstance(code, bool):
            return code
        cur = getattr(cur, "__cause__", None) or getattr(cur, "__context__", None)
    return None


def safe_is_terminal_error(err: BaseException | None) -> bool:
    """Return True strictly for verified HTTP 401 or 404 responses.

    Replaces colab_cli.utils.is_terminal_error, whose `"404" in str(e)` fallback
    falsely treats kernel UUIDs (e.g. `.../048be94f0f7a` or `404b`) in SSL/proxy
    tracebacks as terminal VM deletion.
    """
    if err is None:
        return False
    code = safe_get_status_code(err)
    return code in (401, 404)


def _attr_str(val: Any) -> str:
    if val is None:
        return ""
    if hasattr(val, "value"):
        return str(val.value)
    if hasattr(val, "name"):
        return str(val.name)
    return str(val)


def select_matching_assignment(
    assignments: Sequence[Any],
    *,
    endpoint: str | None = None,
    accelerator: str | None = None,
    allow_accelerator_fallback: bool = False,
) -> Any | None:
    """Find the live Colab assignment corresponding to a tracked session."""
    items = list(assignments or [])
    if not items:
        return None
    ep = (endpoint or "").strip()
    if ep:
        for item in items:
            if str(getattr(item, "endpoint", "") or "").strip() == ep:
                return item
        if not allow_accelerator_fallback:
            return None

    acc = (accelerator or "").strip().upper()
    if acc:
        for item in items:
            item_acc = _attr_str(getattr(item, "accelerator", None)).strip().upper()
            if item_acc == acc or acc in item_acc:
                return item
        return None

    return None if ep else items[0]


def install_safe_colab_patches(
    *,
    disable_prune: bool = True,
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, bool]:
    """Patch colab_cli error classification & prune_session strictly in memory."""
    import colab_cli.commands.execution as exec_mod
    import colab_cli.commands.run as run_mod
    import colab_cli.common as common_mod
    import colab_cli.utils as utils_mod

    utils_mod.get_status_code = safe_get_status_code
    utils_mod.is_terminal_error = safe_is_terminal_error
    exec_mod.is_terminal_error = safe_is_terminal_error
    run_mod.is_terminal_error = safe_is_terminal_error

    prune_patched = False
    state_obj = getattr(common_mod, "state", None)
    if disable_prune and state_obj is not None and hasattr(state_obj, "prune_session"):
        def _suppressed_prune(name: str) -> None:
            msg = (
                f"[safe_colab_exec] suppressed auto prune_session({name!r}) "
                f"during protected exec\n"
            )
            if log_fn is not None:
                log_fn(msg)
            else:
                sys.stderr.write(msg)

        state_obj.prune_session = _suppressed_prune
        prune_patched = True

    return {
        "utils_patched": utils_mod.is_terminal_error is safe_is_terminal_error,
        "execution_patched": exec_mod.is_terminal_error is safe_is_terminal_error,
        "run_patched": run_mod.is_terminal_error is safe_is_terminal_error,
        "prune_suppressed": prune_patched,
    }


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    os.replace(tmp, path)


def _read_json_safe(path: Path | None) -> dict[str, Any]:
    if path is None or not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _cmd_backup_session(session_name: str, backup_path: Path) -> int:
    import colab_cli.common as common_mod

    local = common_mod.state.store.get(session_name)
    if local is None:
        print(json.dumps({"ok": False, "reason": "session_not_in_store", "session": session_name}))
        return 1

    payload = {
        "session_name": local.name,
        "endpoint": local.endpoint,
        "variant": str(local.variant or "DEFAULT"),
        "accelerator": str(local.accelerator or "NONE"),
        "machine_shape": str(local.machine_shape or "STANDARD"),
        "kernel_id": local.kernel_id,
        "session_id": local.session_id,
        "url": local.url,
        "saved_at": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_write_json(backup_path, payload)
    print(
        json.dumps(
            {
                "ok": True,
                "session": local.name,
                "endpoint": local.endpoint,
                "accelerator": payload["accelerator"],
                "backup_path": str(backup_path),
            }
        )
    )
    return 0


def _build_rebound_session_state(
    session_name: str,
    assignment: Any,
    *,
    kernel_id: str | None = None,
    session_id: str | None = None,
) -> Any:
    import colab_cli.common as common_mod
    from colab_cli.state import SessionState

    rpi = getattr(assignment, "runtime_proxy_info", None)
    token = getattr(rpi, "token", "") or ""
    url = getattr(rpi, "url", "") or ""
    expires_at = None
    exp_attr = getattr(rpi, "expires_at", None)
    if callable(exp_attr):
        expires_at = exp_attr()
    elif exp_attr is not None:
        expires_at = exp_attr

    sess = SessionState(
        name=session_name,
        token=token,
        url=url,
        endpoint=str(getattr(assignment, "endpoint", "") or ""),
        token_expires_at=expires_at,
        variant=_attr_str(getattr(assignment, "variant", None)) or "DEFAULT",
        accelerator=_attr_str(getattr(assignment, "accelerator", None)) or "NONE",
        machine_shape=_attr_str(getattr(assignment, "machine_shape", None)) or "STANDARD",
        kernel_id=kernel_id,
        session_id=session_id,
    )
    apply_fn = getattr(common_mod, "_apply_proxy_info", None)
    if callable(apply_fn) and rpi is not None:
        apply_fn(sess, rpi)
    return sess


def _cmd_check_and_rebind(
    session_name: str,
    backup_path: Path | None,
    accelerator: str | None,
) -> int:
    import colab_cli.common as common_mod

    local = common_mod.state.store.get(session_name)
    backup = _read_json_safe(backup_path)

    expected_endpoint = (
        (getattr(local, "endpoint", None) or "")
        or str(backup.get("endpoint") or "")
    ).strip()
    expected_acc = (
        accelerator
        or (getattr(local, "accelerator", None) or "")
        or str(backup.get("accelerator") or "")
    ).strip()
    preserved_kernel_id = getattr(local, "kernel_id", None) or backup.get("kernel_id")
    preserved_session_id = getattr(local, "session_id", None) or backup.get("session_id")

    try:
        assignments = list(common_mod.state.client.list_assignments())
    except Exception as exc:
        print(
            json.dumps(
                {
                    "status": "server_error",
                    "session": session_name,
                    "error": f"{type(exc).__name__}: {exc}",
                    "status_code": safe_get_status_code(exc),
                }
            )
        )
        return 0

    matched = select_matching_assignment(
        assignments,
        endpoint=expected_endpoint or None,
        accelerator=expected_acc or None,
        allow_accelerator_fallback=False,
    )
    if matched is None:
        print(
            json.dumps(
                {
                    "status": "confirmed_absent",
                    "session": session_name,
                    "expected_endpoint": expected_endpoint,
                    "expected_accelerator": expected_acc,
                    "server_endpoints": [str(getattr(a, "endpoint", "")) for a in assignments],
                }
            )
        )
        return 0

    matched_ep = str(getattr(matched, "endpoint", "") or "")
    same_ep = bool(expected_endpoint and matched_ep == expected_endpoint)
    rebound = _build_rebound_session_state(
        session_name,
        matched,
        kernel_id=preserved_kernel_id if same_ep else None,
        session_id=preserved_session_id if same_ep else None,
    )
    common_mod.state.store.add(rebound)

    if backup_path is not None:
        _atomic_write_json(
            backup_path,
            {
                "session_name": rebound.name,
                "endpoint": rebound.endpoint,
                "variant": str(rebound.variant or "DEFAULT"),
                "accelerator": str(rebound.accelerator or "NONE"),
                "machine_shape": str(rebound.machine_shape or "STANDARD"),
                "kernel_id": rebound.kernel_id,
                "session_id": rebound.session_id,
                "url": rebound.url,
                "saved_at": datetime.now(timezone.utc).isoformat(),
            },
        )

    status = "rebound" if local is None else "alive"
    print(
        json.dumps(
            {
                "status": status,
                "session": rebound.name,
                "endpoint": rebound.endpoint,
                "accelerator": str(rebound.accelerator or ""),
                "restored_local": local is None,
            }
        )
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "--safe-mode":
        parser = argparse.ArgumentParser(prog="safe_colab_exec.py --safe-mode")
        parser.add_argument("mode", choices=["backup-session", "check-and-rebind"])
        parser.add_argument("--session", required=True)
        parser.add_argument("--backup-path", default="")
        parser.add_argument("--accelerator", default="")
        ns = parser.parse_args(args[1:])
        install_safe_colab_patches(disable_prune=False)
        bp = Path(ns.backup_path) if ns.backup_path else None
        if ns.mode == "backup-session":
            if bp is None:
                raise SystemExit("--backup-path is required for backup-session")
            return _cmd_backup_session(ns.session, bp)
        return _cmd_check_and_rebind(ns.session, bp, ns.accelerator or None)

    install_safe_colab_patches(disable_prune=True)
    from colab_cli.cli import main as colab_main

    sys.argv = ["colab", *args]
    res = colab_main()
    return int(res) if isinstance(res, int) else 0


if __name__ == "__main__":
    raise SystemExit(main())
