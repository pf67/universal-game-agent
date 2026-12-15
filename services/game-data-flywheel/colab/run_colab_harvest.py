#!/usr/bin/env python3
"""Colab CPU runtime script: harvest Lumine2-data -> optional annotate -> pack TAR -> Drive.

Keeps all active SQLite WAL transactions and raw JPEG frames on fast local VM
storage (`--work-root`, default `/content/flywheel_work`), and writes only atomic
uncompressed `.tar` shards and WAL-free SQLite `.backup()` snapshots to Google Drive.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Sequence

SERVICE_DIR = Path(__file__).resolve().parent.parent
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from flywheel.annotator.teacher_client import create_teacher_client  # noqa: E402
from flywheel.annotator.worker import run_annotation_worker  # noqa: E402
from flywheel.collectors.lumine2_harvester import harvest_lumine2  # noqa: E402
from flywheel.config import FlywheelConfig, load_lumine2_catalog, resolve_config  # noqa: E402
from flywheel.db import FlywheelDB  # noqa: E402
from flywheel.exporter.archive_sync import backup_sqlite_db, pack_episodes_to_tars  # noqa: E402


def _atomic_copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.tmp")
    if tmp.exists():
        tmp.unlink()
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def restore_snapshot_from_drive(drive_root: Path, local_db: Path) -> str | None:
    """Restore latest SQLite snapshot from Drive if local DB does not exist yet."""
    if local_db.is_file():
        return str(local_db)
    candidates = [
        drive_root / "db" / "cloud_flywheel_snapshot.db",
        drive_root / "db" / "local_flywheel_snapshot.db",
    ]
    for cand in candidates:
        if cand.is_file():
            local_db.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cand, local_db)
            return str(cand)
    return None


def _sync_game_tars_to_drive(local_tar_dir: Path, drive_game_dir: Path) -> list[str]:
    copied: list[str] = []
    if not local_tar_dir.is_dir():
        return copied
    for path in sorted(local_tar_dir.iterdir()):
        if not path.is_file():
            continue
        if path.suffix == ".tar" or path.name.endswith("_packed_manifest.json"):
            dst = drive_game_dir / path.name
            _atomic_copy_file(path, dst)
            if path.suffix == ".tar":
                copied.append(str(dst))
    return copied


def _cleanup_game_local_frames(cfg: FlywheelConfig, db: FlywheelDB, game_id: str) -> int:
    """Remove packed local frame dirs for `game_id` to keep Colab /content SSD light."""
    removed_bytes = 0
    with db.connect() as conn:
        rows = conn.execute(
            "SELECT raw_dir FROM episodes WHERE game_id = ? AND source = 'lumine2'",
            (game_id,),
        ).fetchall()
    for row in rows:
        raw_dir = Path(row["raw_dir"])
        if raw_dir.is_dir():
            for f in raw_dir.rglob("*"):
                if f.is_file():
                    removed_bytes += f.stat().st_size
            shutil.rmtree(raw_dir, ignore_errors=True)
    return removed_bytes


def run_colab_harvest(
    *,
    drive_root: Path,
    work_root: Path,
    games: list[str] | None = None,
    max_shards_per_game: int = 2,
    max_episodes_per_shard: int = 8,
    max_events_per_episode: int = 120,
    mode: str = "remote-range",
    endpoint: str | None = None,
    workers: int = 6,
    max_shard_mb: int = 2048,
    annotate_provider: str = "none",
    annotate_model: str | None = None,
    keep_local_frames: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Harvest curated games one-by-one and persist TAR shards + DB snapshot to Drive."""
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    cfg = resolve_config(work_root)
    cfg.ensure_dirs()

    restored_from = restore_snapshot_from_drive(drive_root, cfg.db_path)
    db = FlywheelDB(cfg.db_path)

    if games:
        target_games = games
    else:
        target_games = list(load_lumine2_catalog(cfg).keys())

    drive_snapshot = drive_root / "db" / "cloud_flywheel_snapshot.db"
    results: list[dict[str, Any]] = []

    for game_id in target_games:
        game_tar_stage = cfg.staging_dir / "drive_tars" / game_id
        drive_game_dir = drive_root / "bundles" / "cloud" / game_id
        drive_game_manifest = drive_game_dir / f"cloud_{game_id}_packed_manifest.json"
        if drive_game_manifest.is_file():
            game_tar_stage.mkdir(parents=True, exist_ok=True)
            shutil.copy2(drive_game_manifest, game_tar_stage / drive_game_manifest.name)

        harvest_res = harvest_lumine2(
            cfg=cfg,
            db=db,
            games=[game_id],
            max_shards_per_game=max_shards_per_game,
            max_events_per_episode=max_events_per_episode,
            max_episodes_per_shard=max_episodes_per_shard,
            dry_run=dry_run,
            cleanup_tar=True,
            mode=mode,
            endpoint=endpoint,
            workers=workers,
        )

        annotate_res: dict[str, Any] | None = None
        if not dry_run and annotate_provider != "none":
            teacher = create_teacher_client(
                provider=annotate_provider,
                cfg=cfg,
                model_override=annotate_model,
            )
            annotate_res = run_annotation_worker(
                cfg=cfg,
                db=db,
                teacher=teacher,
                once=True,
                ignore_idle_guard=True,
            )

        pack_res: dict[str, Any] = {}
        synced_tars: list[str] = []
        freed_bytes = 0
        if not dry_run:
            with db.connect() as conn:
                ep_rows = conn.execute(
                    "SELECT episode_id FROM episodes WHERE game_id = ? AND source = 'lumine2'",
                    (game_id,),
                ).fetchall()
            game_ep_ids = tuple(str(r["episode_id"]) for r in ep_rows)
            if game_ep_ids:
                pack_res = pack_episodes_to_tars(
                    db=db,
                    cfg=cfg,
                    out_dir=game_tar_stage,
                    prefix=f"cloud_{game_id}",
                    episode_ids=game_ep_ids,
                    max_shard_mb=max_shard_mb,
                    skip_existing_manifest=True,
                    existing_tars_dir=drive_game_dir,
                )
                synced_tars = _sync_game_tars_to_drive(game_tar_stage, drive_game_dir)
                # Remove staging copies once persisted to Drive.
                for tar_file in game_tar_stage.glob("*.tar"):
                    tar_file.unlink()
                if not keep_local_frames:
                    freed_bytes = _cleanup_game_local_frames(cfg, db, game_id)

            backup_sqlite_db(cfg.db_path, drive_snapshot)

        step_summary = {
            "game_id": game_id,
            "harvest": harvest_res,
            "annotate": annotate_res,
            "pack": pack_res,
            "synced_drive_tars": synced_tars,
            "freed_local_bytes": freed_bytes,
        }
        results.append(step_summary)
        print(json.dumps(step_summary, ensure_ascii=False), flush=True)

    return {
        "drive_root": str(drive_root),
        "work_root": str(work_root),
        "restored_snapshot": restored_from,
        "drive_snapshot": str(drive_snapshot) if not dry_run else None,
        "games_processed": len(results),
        "results": results,
        "db_stats": db.get_stats(),
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Colab CPU Lumine2 harvest -> TAR -> Google Drive sync")
    p.add_argument("--drive-root", default="/content/drive/MyDrive/airi_flywheel_30tb")
    p.add_argument("--work-root", default="/content/flywheel_work")
    p.add_argument("--games", default=None, help="Comma-separated Lumine2 game_ids (default: full catalog)")
    p.add_argument("--max-shards-per-game", type=int, default=2)
    p.add_argument("--max-episodes-per-shard", type=int, default=8)
    p.add_argument("--max-events-per-episode", type=int, default=120)
    p.add_argument("--mode", choices=["remote-range", "full-tar"], default="remote-range")
    p.add_argument("--endpoint", default=None)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--max-shard-mb", type=int, default=2048)
    p.add_argument(
        "--annotate-provider",
        choices=["none", "remote-mimo", "custom-openai", "dry-run"],
        default="none",
    )
    p.add_argument("--annotate-model", default=None)
    p.add_argument("--keep-local-frames", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    games = [g.strip() for g in args.games.split(",") if g.strip()] if args.games else None
    summary = run_colab_harvest(
        drive_root=Path(args.drive_root),
        work_root=Path(args.work_root),
        games=games,
        max_shards_per_game=args.max_shards_per_game,
        max_episodes_per_shard=args.max_episodes_per_shard,
        max_events_per_episode=args.max_events_per_episode,
        mode=args.mode,
        endpoint=args.endpoint,
        workers=args.workers,
        max_shard_mb=args.max_shard_mb,
        annotate_provider=args.annotate_provider,
        annotate_model=args.annotate_model,
        keep_local_frames=args.keep_local_frames,
        dry_run=args.dry_run,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
