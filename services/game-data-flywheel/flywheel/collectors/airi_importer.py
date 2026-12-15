"""Channel 3a: Importer for existing AIRI Pokemon artifacts & execution ledgers."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

from flywheel.action_dsl import gba_buttons_to_dsl
from flywheel.config import FlywheelConfig
from flywheel.db import FlywheelDB
from flywheel.image_utils import compute_screen_diff, resize_and_save_jpeg


def _find_after_frame(
    run_dir: Path,
    samples: list[dict[str, Any]],
    sample_pos: int,
    frame_index: int,
) -> Path | None:
    """Locate the best post-action observation PNG on disk."""
    # Prefer the next recorded sample frameIndex if present on disk.
    for offset in range(1, min(4, len(samples) - sample_pos)):
        next_idx = samples[sample_pos + offset].get("frameIndex")
        if isinstance(next_idx, int):
            candidate = run_dir / f"frame-{next_idx:03d}.png"
            if candidate.is_file():
                return candidate
    # Fallback: next frameIndex+1 or lease-<frameIndex>-*.png
    direct_next = run_dir / f"frame-{frame_index + 1:03d}.png"
    if direct_next.is_file():
        return direct_next
    leases = sorted(run_dir.glob(f"lease-{frame_index:03d}-*.png"))
    if leases:
        return leases[-1]
    return None


def import_pokemon_summary_dir(
    *,
    run_dir: Path,
    cfg: FlywheelConfig,
    db: FlywheelDB,
    include_failed: bool = False,
) -> dict[str, int]:
    """Import one `.codex-artifacts/pokemon-brain-live/<run>` directory."""
    summary_path = run_dir / "summary.json"
    if not summary_path.is_file():
        return {"episodes_created": 0, "events_created": 0, "skipped_missing_frames": 0}

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    samples = summary.get("samples", [])
    if not isinstance(samples, list) or not samples:
        return {"episodes_created": 0, "events_created": 0, "skipped_missing_frames": 0}

    game_meta = summary.get("brainState", {}).get("game", {})
    game_id = str(game_meta.get("id") or "pokemon-leafgreen").replace("-", "_")
    goal = str(summary.get("goal") or "")

    slug = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in run_dir.name)[:48]
    digest = hashlib.sha1(str(run_dir).encode("utf-8")).hexdigest()[:8]
    episode_id = f"airi_pk_{slug}_{digest}"
    source_ref = f"airi_pokemon:{run_dir.name}"

    if db.has_source_ref(source_ref):
        return {"episodes_created": 0, "events_created": 0, "skipped_missing_frames": 0, "skipped_existing": 1}

    ep_dir = cfg.raw_episodes_dir / "pokemon" / game_id / episode_id
    frames_dir = ep_dir / "frames"

    saved_events: list[dict[str, Any]] = []
    skipped_missing = 0

    for idx, sample in enumerate(samples):
        if not isinstance(sample, dict):
            continue
        buttons = sample.get("executedButtons") or []
        if not buttons:
            continue
        if not include_failed and sample.get("executionOk") is False:
            continue

        frame_index = sample.get("frameIndex")
        if not isinstance(frame_index, int):
            continue
        before_path = run_dir / f"frame-{frame_index:03d}.png"
        if not before_path.is_file():
            # Fallback to lease frame 0 if main frame was pruned.
            leases = sorted(run_dir.glob(f"lease-{frame_index:03d}-*.png"))
            before_path = leases[0] if leases else before_path
        if not before_path.is_file():
            skipped_missing += 1
            continue

        after_path = _find_after_frame(run_dir, samples, idx, frame_index)
        if after_path is None or not after_path.is_file():
            skipped_missing += 1
            continue

        try:
            action_dsl = gba_buttons_to_dsl([str(b) for b in buttons])
        except ValueError:
            continue

        frames_dir.mkdir(parents=True, exist_ok=True)
        seq = len(saved_events)
        fb_rel = f"frames/ev_{seq:04d}_before.jpg"
        fa_rel = f"frames/ev_{seq:04d}_after.jpg"
        resize_and_save_jpeg(
            before_path,
            ep_dir / fb_rel,
            max_side=cfg.max_frame_side,
            quality=cfg.jpeg_quality,
        )
        resize_and_save_jpeg(
            after_path,
            ep_dir / fa_rel,
            max_side=cfg.max_frame_side,
            quality=cfg.jpeg_quality,
        )
        diff = compute_screen_diff(ep_dir / fb_rel, ep_dir / fa_rel)
        tags = ["airi_pokemon"]
        if sample.get("screenKind"):
            tags.append(f"screen:{sample['screenKind']}")
        if sample.get("eventKind"):
            tags.append(f"event:{sample['eventKind']}")
        saved_events.append(
            {
                "seq": seq,
                "ts_ms": frame_index * 500,
                "frame_before": fb_rel,
                "frame_after": fa_rel,
                "action_dsl": action_dsl,
                "screen_diff": diff,
                "step_mode": "instant",
                "tags": tags,
            }
        )

    if not saved_events:
        return {
            "episodes_created": 0,
            "events_created": 0,
            "skipped_missing_frames": skipped_missing,
        }

    meta = {
        "episode_id": episode_id,
        "source": "airi_pokemon",
        "genre": "pokemon",
        "game_id": game_id,
        "goal": goal,
        "acceptance_passed": bool(summary.get("acceptance", {}).get("passed", False)),
        "source_dir": str(run_dir),
        "system_prompt_hint": "2D像素回合制宝可梦RPG。根据当前画面状态与目标选择方向键移动或Z(A)/X(B)交互与战斗。",
    }
    (ep_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (ep_dir / "events.jsonl").write_text(
        "\n".join(json.dumps(ev, ensure_ascii=False) for ev in saved_events) + "\n",
        encoding="utf-8",
    )
    inserted = db.upsert_episode_with_events(
        episode_id=episode_id,
        source="airi_pokemon",
        genre="pokemon",
        game_id=game_id,
        raw_dir=str(ep_dir),
        source_ref=source_ref,
        meta=meta,
        events=saved_events,
    )
    return {
        "episodes_created": 1 if inserted else 0,
        "events_created": len(saved_events) if inserted else 0,
        "skipped_missing_frames": skipped_missing,
    }


def _resolve_frame_path(base_dir: Path, raw_ref: str | None) -> Path | None:
    if not raw_ref or not isinstance(raw_ref, str):
        return None
    cleaned = raw_ref.removeprefix("raw-file:")
    p = Path(cleaned)
    if not p.is_absolute():
        p = base_dir / p
    return p if p.is_file() else None


def import_observer_ledger(
    *,
    ledger_path: Path,
    cfg: FlywheelConfig,
    db: FlywheelDB,
) -> dict[str, int]:
    """Import an AIRI episode-ledger(.observer).jsonl file safely."""
    is_observer = ledger_path.name.endswith(".observer.jsonl")
    # Respect execution-observation contract: never read active non-observer ledgers.
    if not is_observer and (time.time() - ledger_path.stat().st_mtime) < 60.0:
        return {"episodes_created": 0, "events_created": 0, "skipped_active": 1}

    source_ref = f"airi_ledger:{ledger_path.resolve()}"
    if db.has_source_ref(source_ref):
        return {"episodes_created": 0, "events_created": 0, "skipped_existing": 1}

    base_dir = ledger_path.parent
    episode_frames: dict[str, dict[str, Any]] = {}
    ordered_records: list[dict[str, Any]] = []
    for raw_line in ledger_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        ep_id_key = str(rec.get("episodeId") or "")
        if not ep_id_key:
            continue
        bucket = episode_frames.setdefault(ep_id_key, {"buttons": [], "before": None, "after": None, "ts": 0})
        if rec.get("frameBefore") or rec.get("observationImagePath"):
            bucket["before"] = bucket["before"] or (rec.get("frameBefore") or rec.get("observationImagePath"))
        if rec.get("frameAfter") or rec.get("afterImagePath"):
            bucket["after"] = rec.get("frameAfter") or rec.get("afterImagePath")
        if rec.get("executedButtons"):
            bucket["buttons"] = rec["executedButtons"]
        elif rec.get("button"):
            bucket["buttons"] = [rec["button"]]
        if rec.get("timestampMs"):
            bucket["ts"] = int(rec["timestampMs"])
        ordered_records.append(rec)

    digest = hashlib.sha1(str(ledger_path).encode("utf-8")).hexdigest()[:10]
    episode_id = f"airi_ledger_{digest}"
    ep_dir = cfg.raw_episodes_dir / "pokemon" / "pokemon_leafgreen" / episode_id

    saved_events: list[dict[str, Any]] = []
    for bucket in episode_frames.values():
        if not bucket["buttons"]:
            continue
        fb = _resolve_frame_path(base_dir, bucket["before"])
        fa = _resolve_frame_path(base_dir, bucket["after"])
        if fb is None or fa is None:
            continue
        try:
            action_dsl = gba_buttons_to_dsl([str(b) for b in bucket["buttons"]])
        except ValueError:
            continue
        seq = len(saved_events)
        fb_rel = f"frames/ev_{seq:04d}_before.jpg"
        fa_rel = f"frames/ev_{seq:04d}_after.jpg"
        resize_and_save_jpeg(fb, ep_dir / fb_rel, max_side=cfg.max_frame_side, quality=cfg.jpeg_quality)
        resize_and_save_jpeg(fa, ep_dir / fa_rel, max_side=cfg.max_frame_side, quality=cfg.jpeg_quality)
        saved_events.append(
            {
                "seq": seq,
                "ts_ms": bucket["ts"] or seq * 500,
                "frame_before": fb_rel,
                "frame_after": fa_rel,
                "action_dsl": action_dsl,
                "screen_diff": compute_screen_diff(ep_dir / fb_rel, ep_dir / fa_rel),
                "step_mode": "instant",
                "tags": ["airi_pokemon", "ledger"],
            }
        )

    if not saved_events:
        return {"episodes_created": 0, "events_created": 0}

    meta = {
        "episode_id": episode_id,
        "source": "airi_pokemon",
        "genre": "pokemon",
        "game_id": "pokemon_leafgreen",
        "source_ledger": str(ledger_path),
    }
    (ep_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (ep_dir / "events.jsonl").write_text(
        "\n".join(json.dumps(ev, ensure_ascii=False) for ev in saved_events) + "\n",
        encoding="utf-8",
    )
    inserted = db.upsert_episode_with_events(
        episode_id=episode_id,
        source="airi_pokemon",
        genre="pokemon",
        game_id="pokemon_leafgreen",
        raw_dir=str(ep_dir),
        source_ref=source_ref,
        meta=meta,
        events=saved_events,
    )
    return {"episodes_created": 1 if inserted else 0, "events_created": len(saved_events) if inserted else 0}


def import_airi_artifacts(
    *,
    root: Path,
    cfg: FlywheelConfig,
    db: FlywheelDB,
    max_runs: int | None = None,
    include_failed: bool = False,
) -> dict[str, int]:
    """Scan a directory tree for Pokemon summary.json runs and episode ledgers."""
    totals = {
        "runs_scanned": 0,
        "episodes_created": 0,
        "events_created": 0,
        "skipped_missing_frames": 0,
    }
    if not root.exists():
        return totals

    summary_dirs = sorted({p.parent for p in root.rglob("summary.json")})
    if max_runs is not None:
        summary_dirs = summary_dirs[:max_runs]

    for run_dir in summary_dirs:
        totals["runs_scanned"] += 1
        res = import_pokemon_summary_dir(
            run_dir=run_dir, cfg=cfg, db=db, include_failed=include_failed
        )
        totals["episodes_created"] += res.get("episodes_created", 0)
        totals["events_created"] += res.get("events_created", 0)
        totals["skipped_missing_frames"] += res.get("skipped_missing_frames", 0)

    for ledger_path in sorted(root.rglob("*ledger*.jsonl")):
        if not ledger_path.is_file():
            continue
        res = import_observer_ledger(ledger_path=ledger_path, cfg=cfg, db=db)
        totals["episodes_created"] += res.get("episodes_created", 0)
        totals["events_created"] += res.get("events_created", 0)

    return totals
