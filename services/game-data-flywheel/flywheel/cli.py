"""Command-line interface for the AIRI Multi-Game Data Flywheel."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Sequence

from flywheel.annotator.teacher_client import create_teacher_client
from flywheel.annotator.worker import run_annotation_worker
from flywheel.benchmark.airi_agent_runner import run_airi_agent_benchmark
from flywheel.benchmark.compare import compare_benchmark_runs
from flywheel.benchmark.pixel_game_runner import (
    DEFAULT_PIXEL_GAME_OUT_ROOT,
    compare_pixel_game_runs,
    run_pixel_game_benchmark,
)
from flywheel.benchmark.policies import Lumine2Policy, Qwen4SashPolicy
from flywheel.benchmark.runner import (
    DEFAULT_BENCHMARK_ROOT,
    load_benchmark_suite,
    run_pokemon_benchmark,
)
from flywheel.benchmark.tiered_agent import run_tiered_agent_benchmark
from flywheel.benchmark.video_export import export_pokemon_video_assets
from flywheel.benchmark.web_game_runner import (
    DEFAULT_WEB_GAME_OUT_ROOT,
    compare_web_game_runs,
    run_web_game_benchmark,
)
from flywheel.collectors.airi_importer import import_airi_artifacts
from flywheel.collectors.bilibili_harvester import harvest_bilibili_video
from flywheel.collectors.lumine2_harvester import export_lumine2_rare_ops_to_atomic_jsonl, harvest_lumine2
from flywheel.collectors.rpg_play_collector import (
    DEFAULT_RPG_OUT_ROOT,
    DEFAULT_RPG_WATCH_ROOTS,
    RpgPlayCollectorController,
    export_human_rpg_to_atomic_jsonl,
)
from flywheel.collectors.walkthrough_extractor import extract_walkthrough_video, scan_inbox_videos
from flywheel.collectors.windows_recorder import record_whitelist_games
from flywheel.config import Genre, VALID_GENRES, resolve_config
from flywheel.daemon import run_daemon
from flywheel.db import FlywheelDB
from flywheel.exporter.archive_sync import (
    backup_sqlite_db,
    pack_directory_to_tar,
    pack_episodes_to_tars,
    unpack_episode_tars,
)
from flywheel.exporter.atomic_sft_packer import export_walkthrough_db_to_atomic_v32
from flywheel.exporter.dashboard_export import export_to_dashboard, sync_dashboard_reviews
from flywheel.exporter.sash_packer import export_sash_dataset


def _print_json(data: object) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m flywheel",
        description="AIRI Multi-Game Data Flywheel (Collect, Annotate, Audit, Pack SASH)",
    )
    parser.add_argument("--data-root", help="Override flywheel data root directory")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init", help="Initialize directories and SQLite database")
    sub.add_parser("status", help="Show flywheel database statistics")

    p_lum = sub.add_parser("harvest-lumine2", help="Stream-harvest curated Lumine2-data shards")
    p_lum.add_argument("--games", help="Comma-separated game_ids (default: catalog)")
    p_lum.add_argument(
        "--mode",
        choices=["remote-range", "full-tar"],
        default="remote-range",
        help="remote-range streams targeted slices without downloading 10GB+ TARs",
    )
    p_lum.add_argument("--endpoint", default=None, help="HF endpoint URL (default: https://huggingface.co)")
    p_lum.add_argument("--workers", type=int, default=4, help="Prefetch/download worker threads")
    p_lum.add_argument("--max-shards-per-game", type=int, default=1)
    p_lum.add_argument("--max-events-per-episode", type=int, default=100)
    p_lum.add_argument(
        "--max-episodes-per-shard",
        type=int,
        default=2,
        help="Max episodes per shard (0 = unlimited)",
    )
    p_lum.add_argument("--dry-run", action="store_true")
    p_lum.add_argument("--keep-tar", action="store_true", help="Do not delete downloaded TAR in full-tar mode")
    p_lum.add_argument("--rare-op-only", action="store_true", help="Filter to rare ops (scroll/drag/hover/Esc/right-click) before MP4 decode")
    p_lum.add_argument("--rare-ops", default=None, help="Comma-separated rare op categories (scroll,drag,hover,cancel_exit)")
    p_lum.add_argument("--export-atomic", default=None, help="Also export harvested rare-op sft_raw_turns.jsonl into Pure-Atomic JSONLs here")

    p_airi = sub.add_parser("import-airi", help="Import AIRI Pokemon summary/ledger artifacts")
    p_airi.add_argument(
        "--root",
        default=None,
        help="Root directory to scan (default: .codex-artifacts/pokemon-brain-live)",
    )
    p_airi.add_argument("--max-runs", type=int, default=None)
    p_airi.add_argument("--include-failed", action="store_true")

    p_bili = sub.add_parser(
        "harvest-bilibili",
        help="Harvest targeted Bilibili multi-P / time-section clips into inbox_videos with provenance manifest",
    )
    p_bili.add_argument("--url", required=True, help="Bilibili URL or bare BV id (e.g. BV1bdxt6fEyW)")
    p_bili.add_argument("--genre", choices=list(VALID_GENRES), required=True)
    p_bili.add_argument("--game", required=True, help="Target game_id (e.g. hearthstone, arknights)")
    p_bili.add_argument("--pages", default=None, help="1-based page list/range (e.g. '1', '1,3', '11-13')")
    p_bili.add_argument("--section", default=None, help="Time slice 'START-END' (e.g. '00:07:05-00:09:15')")
    p_bili.add_argument("--view-mode", choices=["pov", "tournament_ob"], default="pov")
    p_bili.add_argument("--mask-profile", default=None, help="Override anti-leak mask profile")
    p_bili.add_argument("--outcome-hint", default=None, help="Optional verified outcome hint (e.g. 'win')")
    p_bili.add_argument("--max-height", type=int, default=720)
    p_bili.add_argument("--allow-full-video", action="store_true")
    p_bili.add_argument("--overwrite", action="store_true")
    p_bili.add_argument("--extract", action="store_true", help="Immediately run Channel 3b v2 extraction on harvested clips")

    p_vid = sub.add_parser("extract-video", help="Extract transitions from walkthrough MP4 or inbox")
    p_vid.add_argument("--input", help="Single MP4 file path (omit to scan inbox_videos/)")
    p_vid.add_argument("--genre", choices=list(VALID_GENRES), default="card")
    p_vid.add_argument("--game", default="unknown_game")
    p_vid.add_argument("--sample-fps", type=float, default=None)
    p_vid.add_argument("--v2", action="store_true", help="Force Channel 3b v2 Scene Gate + OB Mask + Triplet drag extraction")
    p_vid.add_argument("--view-mode", choices=["pov", "tournament_ob"], default=None)
    p_vid.add_argument("--mask-profile", default=None)
    p_vid.add_argument("--outcome-hint", default=None)

    p_rec = sub.add_parser("record", help="Run non-intrusive Windows whitelist recorder")
    p_rec.add_argument("--games", help="Comma-separated whitelist game_ids")
    p_rec.add_argument("--max-events-per-episode", type=int, default=200)

    p_ann = sub.add_parser("annotate", help="Run hindsight annotation & quality gate worker")
    p_ann.add_argument(
        "--provider",
        choices=["remote-mimo", "local-ninfer", "custom-openai", "opencode-gemini", "dry-run"],
        default="remote-mimo",
    )
    p_ann.add_argument("--model", default=None)
    p_ann.add_argument("--once", action="store_true")
    p_ann.add_argument("--limit", type=int, default=None)
    p_ann.add_argument("--ignore-idle-guard", action="store_true")
    p_ann.add_argument("--enable-dino", action="store_true")

    p_dash = sub.add_parser("export-dashboard", help="Export review bundle for Visual Dashboard")
    p_dash.add_argument("--batch-id", required=True)
    p_dash.add_argument("--limit", type=int, default=100)
    p_dash.add_argument(
        "--statuses",
        default="warn,pass",
        help="Comma-separated verify_status values to include",
    )

    p_sync = sub.add_parser("sync-reviews", help="Sync human reviews from Dashboard back to DB")
    p_sync.add_argument("--run-dir", required=True)

    p_wt_v32 = sub.add_parser(
        "export-walkthrough-v32",
        help="Export verified Channel 3b v2 walkthrough DB episodes to Pure-Atomic v3.2 visual-pointer JSONLs",
    )
    p_wt_v32.add_argument("--out", required=True)
    p_wt_v32.add_argument("--genres", default=None, help="Comma-separated genres filter")
    p_wt_v32.add_argument("--games", default=None, help="Comma-separated game_ids filter")
    p_wt_v32.add_argument("--coord-space", choices=["pixel", "norm1000"], default="pixel")
    p_wt_v32.add_argument("--no-outcome-gate", action="store_true")
    p_wt_v32.add_argument("--val-ratio", type=float, default=0.12)

    p_pack = sub.add_parser("export-sash", help="Export SASH-aligned Stage 1 & Stage 2 JSONL")
    p_pack.add_argument("--out", required=True)
    p_pack.add_argument("--val-ratio", type=float, default=0.10)
    p_pack.add_argument("--no-balance", action="store_true")
    p_pack.add_argument("--rare-op-only", action="store_true", help="Filter SASH export to drag/wheel/hover/rclick/ESC")
    p_pack.add_argument("--tar-out", default=None, help="Optional single uncompressed .tar output path")

    p_pe = sub.add_parser("pack-episodes", help="Pack DB episodes and frames into Drive-safe TAR shards")
    p_pe.add_argument("--out", required=True)
    p_pe.add_argument("--prefix", default="episodes")
    p_pe.add_argument("--statuses", default=None, help="Comma-separated episode statuses filter")
    p_pe.add_argument("--genres", default=None, help="Comma-separated genre filter")
    p_pe.add_argument("--max-shard-mb", type=int, default=512)
    p_pe.add_argument("--no-skip-existing", action="store_true")

    p_ue = sub.add_parser("unpack-episodes", help="Unpack episode TAR shards into local data root & DB")
    p_ue.add_argument("--tar", nargs="+", required=True, help="TAR files or directories containing .tar shards")
    p_ue.add_argument("--overwrite", action="store_true")

    p_bk = sub.add_parser("backup-db", help="Create a WAL-free SQLite snapshot safe for Drive")
    p_bk.add_argument("--out", required=True)

    p_daemon = sub.add_parser("daemon", help="Run continuous flywheel daemon")
    p_daemon.add_argument(
        "--provider",
        choices=["remote-mimo", "local-ninfer", "custom-openai", "dry-run"],
        default="remote-mimo",
    )
    p_daemon.add_argument("--model", default=None)
    p_daemon.add_argument("--enable-recorder", action="store_true")
    p_daemon.add_argument("--no-http", action="store_true")
    p_daemon.add_argument("--scan-interval", type=float, default=60.0)
    p_daemon.add_argument("--enable-dino", action="store_true")

    p_bench = sub.add_parser(
        "bench-pokemon",
        help="Run deterministic headless Pokemon GBA benchmark (Lumine2 or Qwen4-SASH)",
    )
    p_bench.add_argument(
        "--arm",
        choices=[
            "lumine2",
            "qwen4-finetuned",
            "qwen4-base",
            "airi-qwen4-base",
            "airi-qwen4-finetuned",
            "airi-tiered-qwen4-base",
            "airi-tiered-qwen4-finetuned",
        ],
        required=True,
    )
    p_bench.add_argument("--run-id", default=None)
    p_bench.add_argument("--suite", default=None, help="Path to pokemon_ab_suite.json")
    p_bench.add_argument("--scenarios", default=None, help="Comma-separated scenario IDs")
    p_bench.add_argument("--api-url", default=None)
    p_bench.add_argument("--model", default=None)
    p_bench.add_argument("--model-label", default=None)
    p_bench.add_argument("--max-steps", type=int, default=None)
    p_bench.add_argument("--max-game-frames", type=int, default=None)
    p_bench.add_argument("--out-root", default=None)
    p_bench.add_argument("--no-dashboard", action="store_true")
    p_bench.add_argument("--disable-thinking", action="store_true")
    p_bench.add_argument("--image-scale", type=int, default=1)

    p_cmp = sub.add_parser(
        "compare-pokemon",
        help="Generate side-by-side comparison tables across Pokemon benchmark runs",
    )
    p_cmp.add_argument("--runs", nargs="+", required=True, help="Benchmark run directories or summary.json paths")
    p_cmp.add_argument("--out", default=None, help="Output directory for compare-report.md and JSON")

    p_vid = sub.add_parser(
        "export-pokemon-video",
        help="Export clean GBA clips, 1080p 2x2 comparison videos, keyframes, and raw archive",
    )
    p_vid.add_argument("--runs", nargs="+", required=True, help="Benchmark run directories or summary.json paths")
    p_vid.add_argument("--out", required=True, help="Output asset bundle directory")
    p_vid.add_argument("--compare-dir", default=None, help="Optional compare directory containing compare-report.md")
    p_vid.add_argument("--title", default=None, help="Override video bundle main title")
    p_vid.add_argument("--skip-clean", action="store_true", help="Skip individual 1440x960 clean clips")
    p_vid.add_argument("--skip-archive", action="store_true", help="Skip tar.gz archive creation")

    p_web = sub.add_parser(
        "bench-web-game",
        help="Run generic profile-driven web-game validation suite (default: Secret World: Hegemony)",
    )
    p_web.add_argument(
        "--arm",
        choices=["heuristic-smoke", "bare-think", "airi-tiered-no-diag", "airi-tiered-full"],
        default="heuristic-smoke",
    )
    p_web.add_argument("--suite", default=None, help="Path to declarative GameValidationProfile JSON")
    p_web.add_argument("--run-id", default=None)
    p_web.add_argument("--matches", type=int, default=1)
    p_web.add_argument("--max-steps", type=int, default=12)
    p_web.add_argument("--api-url", default=None)
    p_web.add_argument("--model", default=None)
    p_web.add_argument("--api-key-env", default=None)
    p_web.add_argument(
        "--thinking-protocol",
        choices=["auto", "qwen-local", "gemini-openai", "openai-reasoning", "none"],
        default=None,
    )
    p_web.add_argument("--dump-training-trace", action="store_true")
    p_web.add_argument("--out-root", default=None)
    p_web.add_argument("--no-dashboard", action="store_true")

    p_web_cmp = sub.add_parser(
        "compare-web-game",
        help="Generate L1-L4 side-by-side comparison reports across web-game validation runs",
    )
    p_web_cmp.add_argument("--runs", nargs="+", required=True, help="Web-game run directories or summary.json paths")
    p_web_cmp.add_argument("--out", default=None, help="Output directory for compare-report.md and JSON")

    p_pix = sub.add_parser(
        "bench-pixel-game",
        help="Run generic declarative pixel/gamepad validation suite",
    )
    p_pix.add_argument(
        "--arm",
        choices=["heuristic-smoke", "bare-think", "airi-tiered-no-diag", "airi-tiered-full"],
        default="airi-tiered-full",
    )
    p_pix.add_argument("--suite", default=None, help="Path to declarative pixel suite JSON")
    p_pix.add_argument("--scenario", default="all", help="Scenario ID or 'all'")
    p_pix.add_argument("--run-id", default=None)
    p_pix.add_argument("--max-steps", type=int, default=None)
    p_pix.add_argument("--api-url", default=None)
    p_pix.add_argument("--model", default=None)
    p_pix.add_argument("--api-key-env", default=None)
    p_pix.add_argument(
        "--thinking-protocol",
        choices=["auto", "qwen-local", "gemini-openai", "openai-reasoning", "none"],
        default=None,
    )
    p_pix.add_argument("--dump-training-trace", action="store_true")
    p_pix.add_argument("--ocr-url", default=None)
    p_pix.add_argument("--auto-ocr", action="store_true", help="Start and manage local WSL RapidOCR server automatically")
    p_pix.add_argument("--ocr-port", type=int, default=18086)
    p_pix.add_argument("--out-root", default=None)
    p_pix.add_argument("--no-dashboard", action="store_true")

    p_pix_cmp = sub.add_parser(
        "compare-pixel-game",
        help="Generate L1-L4 side-by-side comparison reports across pixel-game validation runs",
    )
    p_pix_cmp.add_argument("--runs", nargs="+", required=True, help="Pixel-game run directories or summary.json paths")
    p_pix_cmp.add_argument("--out", default=None, help="Output directory for compare-report.md and JSON")

    p_rpg = sub.add_parser(
        "rpg-collect",
        help="Auto-collect human RPG gameplay from watched game directories or export Pure-Atomic JSONL",
    )
    p_rpg.add_argument(
        "--watch-dir",
        action="append",
        default=None,
        help="Watched game root directory (repeatable; defaults to C:\\Games\\rpg)",
    )
    p_rpg.add_argument(
        "--out-dir",
        default=None,
        help=f"Raw episode output directory (default: {DEFAULT_RPG_OUT_ROOT})",
    )
    p_rpg.add_argument("--gui", action="store_true", help="Launch compact always-on-top collector GUI")
    p_rpg.add_argument(
        "--export-atomic",
        default=None,
        help="Export captured human RPG episodes into Pure-Atomic JSONL at this directory and exit",
    )
    p_rpg.add_argument("--min-diff", type=float, default=0.003, help="Minimum screen diff ratio to keep an event")
    p_rpg.add_argument("--max-events-per-episode", type=int, default=200, help="Max events per episode shard")
    p_rpg.add_argument("--register-db", action="store_true", help="Register finalized episodes in FlywheelDB")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = resolve_config(args.data_root)
    cfg.ensure_dirs()
    db = FlywheelDB(cfg.db_path)

    if args.command == "init":
        _print_json({"status": "initialized", "data_root": str(cfg.data_root), "db": str(cfg.db_path)})
        return 0

    if args.command == "status":
        _print_json({"data_root": str(cfg.data_root), **db.get_stats()})
        return 0

    if args.command == "harvest-lumine2":
        games = [g.strip() for g in args.games.split(",") if g.strip()] if args.games else None
        rare_ops = [op.strip() for op in args.rare_ops.split(",") if op.strip()] if args.rare_ops else None
        res = harvest_lumine2(
            cfg=cfg,
            db=db,
            games=games,
            max_shards_per_game=args.max_shards_per_game,
            max_events_per_episode=args.max_events_per_episode,
            max_episodes_per_shard=args.max_episodes_per_shard,
            dry_run=args.dry_run,
            cleanup_tar=not args.keep_tar,
            mode=args.mode,
            endpoint=args.endpoint,
            workers=args.workers,
            rare_op_only=args.rare_op_only,
            rare_ops=rare_ops,
        )
        if args.export_atomic and not args.dry_run:
            res["atomic_export"] = export_lumine2_rare_ops_to_atomic_jsonl(
                raw_root=cfg.raw_episodes_dir,
                export_dir=Path(args.export_atomic),
            )
        _print_json(res)
        return 0

    if args.command == "import-airi":
        root = (
            Path(args.root)
            if args.root
            else (cfg.repo_root / ".codex-artifacts" / "pokemon-brain-live")
        )
        res = import_airi_artifacts(
            root=root,
            cfg=cfg,
            db=db,
            max_runs=args.max_runs,
            include_failed=args.include_failed,
        )
        _print_json(res)
        return 0

    if args.command == "harvest-bilibili":
        genre: Genre = args.genre
        res = harvest_bilibili_video(
            url_or_bvid=args.url,
            genre=genre,
            game_id=args.game,
            cfg=cfg,
            pages=args.pages,
            clip_range=args.section,
            view_mode=args.view_mode,
            mask_profile=args.mask_profile,
            outcome_hint=args.outcome_hint,
            max_height=args.max_height,
            allow_full_video=args.allow_full_video,
            overwrite=args.overwrite,
        )
        if args.extract:
            extracted = []
            for clip in res.get("clips") or []:
                extracted.append(
                    extract_walkthrough_video(
                        video_path=Path(clip["video_file"]),
                        genre=genre,
                        game_id=args.game,
                        cfg=cfg,
                        db=db,
                        enable_v2=True,
                    )
                )
            res["extracted"] = extracted
        _print_json(res)
        return 0

    if args.command == "extract-video":
        if args.input:
            genre: Genre = args.genre
            res = extract_walkthrough_video(
                video_path=Path(args.input),
                genre=genre,
                game_id=args.game,
                cfg=cfg,
                db=db,
                sample_fps=args.sample_fps,
                enable_v2=True if args.v2 else None,
                view_mode=args.view_mode,
                mask_profile=args.mask_profile,
                outcome_hint=args.outcome_hint,
            )
        else:
            res = scan_inbox_videos(cfg=cfg, db=db)
        _print_json(res)
        return 0

    if args.command == "record":
        games = [g.strip() for g in args.games.split(",") if g.strip()] if args.games else None
        res = record_whitelist_games(
            cfg=cfg,
            db=db,
            game_filter=games,
            max_events_per_episode=args.max_events_per_episode,
        )
        _print_json(res)
        return 0

    if args.command == "annotate":
        teacher = create_teacher_client(
            provider=args.provider, cfg=cfg, model_override=args.model
        )
        res = run_annotation_worker(
            cfg=cfg,
            db=db,
            teacher=teacher,
            once=args.once,
            limit=args.limit,
            dino_url=cfg.dino_url if args.enable_dino else None,
            ignore_idle_guard=args.ignore_idle_guard,
        )
        _print_json(res)
        return 0

    if args.command == "export-dashboard":
        statuses = tuple(s.strip() for s in args.statuses.split(",") if s.strip())
        res = export_to_dashboard(
            db=db,
            cfg=cfg,
            batch_id=args.batch_id,
            statuses=statuses,
            limit=args.limit,
        )
        _print_json(res)
        return 0

    if args.command == "sync-reviews":
        res = sync_dashboard_reviews(db=db, run_dir=Path(args.run_dir))
        _print_json(res)
        return 0

    if args.command == "export-walkthrough-v32":
        genres = [g.strip() for g in args.genres.split(",") if g.strip()] if args.genres else None
        games = [g.strip() for g in args.games.split(",") if g.strip()] if args.games else None
        res = export_walkthrough_db_to_atomic_v32(
            db_path=cfg.db_path,
            out_dir=Path(args.out),
            genres=genres,
            game_ids=games,
            outcome_gate=not args.no_outcome_gate,
            coord_space=args.coord_space,
            val_ratio=args.val_ratio,
        )
        _print_json(res)
        return 0

    if args.command == "export-sash":
        res = export_sash_dataset(
            db=db,
            cfg=cfg,
            out_dir=Path(args.out),
            val_ratio=args.val_ratio,
            balance_genres=not args.no_balance,
            rare_op_only=args.rare_op_only,
        )
        if args.tar_out:
            res["tar_bundle"] = pack_directory_to_tar(
                src_dir=Path(args.out),
                tar_path=Path(args.tar_out),
            )
        _print_json(res)
        return 0

    if args.command == "pack-episodes":
        statuses = tuple(s.strip() for s in args.statuses.split(",") if s.strip()) if args.statuses else None
        genres = tuple(g.strip() for g in args.genres.split(",") if g.strip()) if args.genres else None
        res = pack_episodes_to_tars(
            db=db,
            cfg=cfg,
            out_dir=Path(args.out),
            prefix=args.prefix,
            statuses=statuses,
            genres=genres,
            max_shard_mb=args.max_shard_mb,
            skip_existing_manifest=not args.no_skip_existing,
        )
        _print_json(res)
        return 0

    if args.command == "unpack-episodes":
        res = unpack_episode_tars(
            tar_paths=[Path(p) for p in args.tar],
            db=db,
            cfg=cfg,
            overwrite_existing=args.overwrite,
        )
        _print_json(res)
        return 0

    if args.command == "backup-db":
        res = backup_sqlite_db(src_db=cfg.db_path, dst_db=Path(args.out))
        _print_json(res)
        return 0

    if args.command == "daemon":
        run_daemon(
            cfg=cfg,
            db=db,
            provider=args.provider,
            model_override=args.model,
            enable_recorder=args.enable_recorder,
            scan_interval_secs=args.scan_interval,
            enable_http=not args.no_http,
            dino_url=cfg.dino_url if args.enable_dino else None,
        )
        return 0

    if args.command == "bench-pokemon":
        suite = load_benchmark_suite(args.suite)
        run_id = args.run_id or f"{args.arm}-{datetime.now():%Y%m%d-%H%M%S}"
        scenarios = (
            [s.strip() for s in args.scenarios.split(",") if s.strip()]
            if args.scenarios
            else None
        )
        if args.arm in ("airi-tiered-qwen4-base", "airi-tiered-qwen4-finetuned"):
            upstream_base = (
                args.api_url.replace("/v1/chat/completions", "").replace("/v1", "").rstrip("/")
                if args.api_url
                else "http://127.0.0.1:18080"
            )
            api_model = args.model or "qwen4-35b-a3b"
            res = run_tiered_agent_benchmark(
                suite=suite,
                cfg=cfg,
                run_id=run_id,
                arm_id=args.arm,
                model_label=args.model_label or api_model,
                api_model=api_model,
                upstream_base=upstream_base,
                scenario_ids=scenarios,
                out_root=args.out_root,
                max_steps_override=args.max_steps,
                export_dashboard=not args.no_dashboard,
            )
            _print_json(res)
            return 0
        if args.arm in ("airi-qwen4-base", "airi-qwen4-finetuned"):
            upstream_base = (
                args.api_url.replace("/v1/chat/completions", "").replace("/v1", "").rstrip("/")
                if args.api_url
                else "http://127.0.0.1:18080"
            )
            api_model = args.model or "qwen4-35b-a3b"
            res = run_airi_agent_benchmark(
                suite=suite,
                cfg=cfg,
                run_id=run_id,
                arm_id=args.arm,
                model_label=args.model_label or api_model,
                api_model=api_model,
                upstream_base=upstream_base,
                scenario_ids=scenarios,
                out_root=args.out_root,
                max_steps_override=args.max_steps,
                export_dashboard=not args.no_dashboard,
            )
            _print_json(res)
            return 0
        if args.arm == "lumine2":
            policy = Lumine2Policy(
                api_url=args.api_url or "http://127.0.0.1:8000/v1/chat/completions",
                model=args.model or "Lumine2",
                prompt_path=suite.get("lumine2_prompt_path"),
                modes_dir=suite.get("lumine2_modes_dir"),
            )
        else:
            policy = Qwen4SashPolicy(
                api_url=args.api_url or "http://127.0.0.1:18080/v1/chat/completions",
                model=args.model or "auto",
                model_label=args.model_label,
                arm_id=args.arm,
                config_dir=cfg.config_dir,
                image_scale=args.image_scale,
                disable_thinking=args.disable_thinking,
            )
        policy.health_check()
        res = run_pokemon_benchmark(
            policy=policy,
            suite=suite,
            cfg=cfg,
            run_id=run_id,
            scenario_ids=scenarios,
            out_root=args.out_root,
            max_steps_override=args.max_steps,
            max_game_frames_override=args.max_game_frames,
            export_dashboard=not args.no_dashboard,
        )
        _print_json(res)
        return 0

    if args.command == "compare-pokemon":
        out_dir = Path(args.out) if args.out else (DEFAULT_BENCHMARK_ROOT / "compare-latest")
        res = compare_benchmark_runs(run_dirs=args.runs, out_dir=out_dir)
        _print_json(res)
        return 0

    if args.command == "export-pokemon-video":
        res = export_pokemon_video_assets(
            run_dirs=args.runs,
            out_dir=Path(args.out),
            compare_dir=Path(args.compare_dir) if args.compare_dir else None,
            title=args.title,
            skip_clean=args.skip_clean,
            skip_archive=args.skip_archive,
        )
        _print_json(res)
        return 0

    if args.command == "bench-web-game":
        run_id = args.run_id or f"web-{args.arm}-{datetime.now():%Y%m%d-%H%M%S}"
        res = run_web_game_benchmark(
            suite_path=args.suite,
            cfg=cfg,
            run_id=run_id,
            arm_id=args.arm,
            matches=args.matches,
            max_steps=args.max_steps,
            api_url=args.api_url,
            model=args.model,
            api_key_env=args.api_key_env,
            thinking_protocol=args.thinking_protocol,
            dump_training_trace=args.dump_training_trace,
            out_root=args.out_root,
            export_dashboard=not args.no_dashboard,
        )
        _print_json(res)
        return 0

    if args.command == "compare-web-game":
        out_dir = Path(args.out) if args.out else (DEFAULT_WEB_GAME_OUT_ROOT / "compare-latest")
        res = compare_web_game_runs(run_dirs=args.runs, out_dir=out_dir)
        _print_json(res)
        return 0

    if args.command == "bench-pixel-game":
        run_id = args.run_id or f"pixel-{args.arm}-{datetime.now():%Y%m%d-%H%M%S}"
        res = run_pixel_game_benchmark(
            suite_path=args.suite,
            cfg=cfg,
            run_id=run_id,
            scenario=args.scenario,
            arm_id=args.arm,
            max_steps=args.max_steps,
            api_url=args.api_url,
            model=args.model,
            api_key_env=args.api_key_env,
            thinking_protocol=args.thinking_protocol,
            dump_training_trace=args.dump_training_trace,
            ocr_url=args.ocr_url,
            auto_ocr=args.auto_ocr,
            ocr_port=args.ocr_port,
            out_root=args.out_root,
            export_dashboard=not args.no_dashboard,
        )
        _print_json(res)
        return 0

    if args.command == "compare-pixel-game":
        out_dir = Path(args.out) if args.out else (DEFAULT_PIXEL_GAME_OUT_ROOT / "compare-latest")
        res = compare_pixel_game_runs(run_dirs=args.runs, out_dir=out_dir)
        _print_json(res)
        return 0

    if args.command == "rpg-collect":
        out_dir = Path(args.out_dir) if args.out_dir else DEFAULT_RPG_OUT_ROOT
        if args.export_atomic:
            res = export_human_rpg_to_atomic_jsonl(raw_root=out_dir, export_dir=Path(args.export_atomic))
            _print_json(res)
            return 0
        if args.gui:
            service_dir = str(Path(__file__).resolve().parent.parent)
            if service_dir not in sys.path:
                sys.path.insert(0, service_dir)
            from tools.rpg_collector_gui import launch_rpg_collector_gui

            return launch_rpg_collector_gui(auto_start=True)

        watch_roots = args.watch_dir if args.watch_dir else [str(p) for p in DEFAULT_RPG_WATCH_ROOTS]
        ctrl = RpgPlayCollectorController(
            watch_roots=watch_roots,
            out_root=out_dir,
            max_events_per_episode=args.max_events_per_episode,
            min_screen_diff=args.min_diff,
            db=db if args.register_db else None,
        )
        ctrl.start()
        try:
            while True:
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
        final_status = ctrl.stop()
        _print_json(asdict(final_status))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
