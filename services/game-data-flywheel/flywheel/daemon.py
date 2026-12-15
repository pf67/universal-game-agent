"""Background daemon supervisor and localhost read-only status HTTP server."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI

from flywheel.annotator.idle_guard import check_local_gpu_idle
from flywheel.annotator.teacher_client import create_teacher_client
from flywheel.annotator.worker import run_annotation_worker
from flywheel.collectors.airi_importer import import_airi_artifacts
from flywheel.collectors.walkthrough_extractor import scan_inbox_videos
from flywheel.collectors.windows_recorder import record_whitelist_games
from flywheel.config import FlywheelConfig, load_whitelist_profiles
from flywheel.db import FlywheelDB


def create_status_app(
    *,
    cfg: FlywheelConfig,
    db: FlywheelDB,
    worker_state: dict[str, Any],
) -> FastAPI:
    """Create lightweight read-only localhost status API."""
    app = FastAPI(title="AIRI Game Data Flywheel", version="0.1.0")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "service": "game-data-flywheel"}

    @app.get("/status")
    def status() -> dict[str, Any]:
        profiles = load_whitelist_profiles(cfg.config_dir)
        idle, idle_reason = check_local_gpu_idle(profiles)
        return {
            "status": "ok",
            "db_path": str(cfg.db_path),
            "local_gpu_idle": idle,
            "local_gpu_reason": idle_reason,
            "workers": worker_state,
            "stats": db.get_stats(),
        }

    return app


def run_daemon(
    *,
    cfg: FlywheelConfig,
    db: FlywheelDB,
    provider: str = "remote-mimo",
    model_override: str | None = None,
    enable_recorder: bool = False,
    airi_roots: list[Path] | None = None,
    scan_interval_secs: float = 60.0,
    enable_http: bool = True,
    dino_url: str | None = None,
) -> None:
    """Run collector scanner, optional recorder, idle annotator, and status HTTP server."""
    cfg.ensure_dirs()
    stop_event = threading.Event()
    worker_state: dict[str, Any] = {
        "scanner": "starting",
        "annotator": "starting",
        "recorder": "enabled" if enable_recorder else "disabled",
    }

    default_roots = airi_roots or [cfg.repo_root / ".codex-artifacts" / "pokemon-brain-live"]

    def scanner_loop() -> None:
        worker_state["scanner"] = "running"
        while not stop_event.is_set():
            try:
                scan_inbox_videos(cfg=cfg, db=db)
                for root in default_roots:
                    if root.exists():
                        import_airi_artifacts(root=root, cfg=cfg, db=db)
            except Exception as exc:  # noqa: BLE001
                worker_state["scanner_error"] = str(exc)
            stop_event.wait(scan_interval_secs)
        worker_state["scanner"] = "stopped"

    def annotator_loop() -> None:
        worker_state["annotator"] = f"running:{provider}"
        try:
            teacher = create_teacher_client(
                provider=provider, cfg=cfg, model_override=model_override
            )
            run_annotation_worker(
                cfg=cfg,
                db=db,
                teacher=teacher,
                once=False,
                dino_url=dino_url,
                stop_event=stop_event,
            )
        except Exception as exc:  # noqa: BLE001
            worker_state["annotator"] = f"error:{exc}"
        else:
            worker_state["annotator"] = "stopped"

    threads = [
        threading.Thread(target=scanner_loop, name="flywheel-scanner", daemon=True),
        threading.Thread(target=annotator_loop, name="flywheel-annotator", daemon=True),
    ]
    if enable_recorder:
        def recorder_loop() -> None:
            worker_state["recorder"] = "running"
            try:
                record_whitelist_games(cfg=cfg, db=db, stop_event=stop_event)
            except Exception as exc:  # noqa: BLE001
                worker_state["recorder"] = f"error:{exc}"
            else:
                worker_state["recorder"] = "stopped"

        threads.append(threading.Thread(target=recorder_loop, name="flywheel-recorder", daemon=True))

    for t in threads:
        t.start()

    server: uvicorn.Server | None = None
    if enable_http:
        app = create_status_app(cfg=cfg, db=db, worker_state=worker_state)
        u_cfg = uvicorn.Config(
            app,
            host=cfg.status_host,
            port=cfg.status_port,
            log_level="warning",
        )
        server = uvicorn.Server(u_cfg)
        http_thread = threading.Thread(target=server.run, name="flywheel-http", daemon=True)
        http_thread.start()

    try:
        while not stop_event.is_set():
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        if server is not None:
            server.should_exit = True
        for t in threads:
            t.join(timeout=5.0)
