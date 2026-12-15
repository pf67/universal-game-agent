"""Google Drive 30 TB TAR archive sync & SQLite snapshot helpers.

Google Drive FUSE degrades or stalls when hosting thousands of small JPEG frames
or live SQLite WAL files. This module keeps active I/O on local disk (`/content`
on Colab or `tmp/` on Windows) and exchanges only:
1. Uncompressed POSIX-safe `.tar` episode shards (with full annotations + JPEGs),
2. Atomic SQLite `.backup()` snapshots (no open `-wal`/`-shm` sidecars), and
3. Single-TAR SASH training / code kits.
"""

from __future__ import annotations

import io
import json
import os
import sqlite3
import tarfile
from pathlib import Path, PurePosixPath
from typing import Any, Sequence

from flywheel.config import FlywheelConfig
from flywheel.db import FlywheelDB, utc_now_iso

DEFAULT_EXCLUDES: tuple[str, ...] = (
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".git",
    ".DS_Store",
)


def _normalize_rel_posix(rel: str) -> str:
    """Normalize a relative file path to safe POSIX forward-slash form."""
    cleaned = rel.replace("\\", "/").strip("/")
    parts = [p for p in PurePosixPath(cleaned).parts if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts) or PurePosixPath(cleaned).is_absolute():
        raise ValueError(f"Unsafe relative path inside archive: {rel!r}")
    return "/".join(parts)


def _atomic_tar_begin(tar_path: Path) -> tuple[Path, tarfile.TarFile]:
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = tar_path.with_name(f"{tar_path.name}.tmp")
    if tmp_path.exists():
        tmp_path.unlink()
    return tmp_path, tarfile.open(tmp_path, "w")


def _atomic_tar_commit(tmp_path: Path, tar_path: Path, tf: tarfile.TarFile) -> None:
    try:
        tf.close()
        os.replace(tmp_path, tar_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def backup_sqlite_db(src_db: Path, dst_db: Path) -> dict[str, Any]:
    """Create an atomic, WAL-free SQLite snapshot safe for Google Drive storage."""
    src = Path(src_db)
    dst = Path(dst_db)
    if not src.is_file():
        raise FileNotFoundError(f"Source SQLite database not found: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.with_name(f"{dst.name}.tmp")
    if tmp_dst.exists():
        tmp_dst.unlink()

    src_conn: sqlite3.Connection | None = None
    dst_conn: sqlite3.Connection | None = None
    try:
        src_conn = sqlite3.connect(str(src), timeout=30.0)
        dst_conn = sqlite3.connect(str(tmp_dst), timeout=30.0)
        src_conn.backup(dst_conn)
        dst_conn.execute("PRAGMA journal_mode=DELETE;")
        dst_conn.commit()
    except Exception:
        if dst_conn is not None:
            dst_conn.close()
            dst_conn = None
        if tmp_dst.exists():
            tmp_dst.unlink()
        raise
    finally:
        if src_conn is not None:
            src_conn.close()
        if dst_conn is not None:
            dst_conn.close()

    os.replace(tmp_dst, dst)
    return {
        "src_db": str(src),
        "dst_db": str(dst),
        "bytes": dst.stat().st_size,
    }


def pack_directory_to_tar(
    *,
    src_dir: Path,
    tar_path: Path,
    arc_prefix: str = "",
    exclude_names: tuple[str, ...] = DEFAULT_EXCLUDES,
) -> dict[str, Any]:
    """Pack a directory tree into a POSIX uncompressed TAR atomically."""
    root = Path(src_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Source directory not found: {root}")

    prefix = _normalize_rel_posix(arc_prefix) if arc_prefix.strip("/") else ""
    excluded = set(exclude_names)
    files_packed = 0
    total_bytes = 0

    tmp_path, tf = _atomic_tar_begin(Path(tar_path))
    try:
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(root)
            if any(part in excluded or part.endswith(".pyc") for part in rel.parts):
                continue
            arcname = f"{prefix}/{rel.as_posix()}" if prefix else rel.as_posix()
            tf.add(path, arcname=arcname, recursive=False)
            files_packed += 1
            total_bytes += path.stat().st_size
        _atomic_tar_commit(tmp_path, Path(tar_path), tf)
    except Exception:
        try:
            tf.close()
        except Exception:
            pass
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    return {
        "src_dir": str(root),
        "tar_path": str(tar_path),
        "files_packed": files_packed,
        "content_bytes": total_bytes,
        "tar_bytes": Path(tar_path).stat().st_size,
    }


def _build_episode_manifest(ep: dict[str, Any], events: list[dict[str, Any]]) -> dict[str, Any]:
    norm_events: list[dict[str, Any]] = []
    for ev in events:
        norm_events.append(
            {
                "seq": int(ev["seq"]),
                "ts_ms": int(ev["ts_ms"]),
                "frame_before": _normalize_rel_posix(str(ev["frame_before"])),
                "frame_after": _normalize_rel_posix(str(ev["frame_after"])),
                "action_dsl": str(ev["action_dsl"]),
                "screen_diff": float(ev.get("screen_diff", 0.0)),
                "step_mode": str(ev.get("step_mode") or "instant"),
                "thought_text": ev.get("thought_text"),
                "expected_outcome": ev.get("expected_outcome"),
                "observed_outcome": ev.get("observed_outcome"),
                "tags": json.loads(ev.get("tags_json") or "[]"),
                "confidence": ev.get("confidence"),
                "verify_status": str(ev.get("verify_status") or "pending"),
                "verify_reasons": json.loads(ev.get("verify_reasons_json") or "[]"),
                "human_review_status": ev.get("human_review_status"),
                "teacher_model": ev.get("teacher_model"),
                "annotated_at": ev.get("annotated_at"),
            }
        )

    return {
        "schema_version": 1,
        "packed_at": utc_now_iso(),
        "episode": {
            "episode_id": str(ep["episode_id"]),
            "source": str(ep["source"]),
            "genre": str(ep["genre"]),
            "game_id": str(ep["game_id"]),
            "status": str(ep["status"]),
            "frame_count": int(ep.get("frame_count") or 0),
            "event_count": int(ep.get("event_count") or len(norm_events)),
            "think_count": int(ep.get("think_count") or 0),
            "quality_score": ep.get("quality_score"),
            "source_ref": ep.get("source_ref"),
            "meta": json.loads(ep.get("meta_json") or "{}"),
            "error_msg": ep.get("error_msg"),
            "created_at": ep.get("created_at"),
            "updated_at": ep.get("updated_at"),
        },
        "events": norm_events,
    }


def _collect_episode_frames(raw_dir: Path, events: list[dict[str, Any]]) -> list[tuple[str, Path]]:
    seen: set[str] = set()
    frames: list[tuple[str, Path]] = []
    for ev in events:
        for key in ("frame_before", "frame_after"):
            rel_posix = ev[key]
            if rel_posix in seen:
                continue
            seen.add(rel_posix)
            src = raw_dir / Path(*PurePosixPath(rel_posix).parts)
            if src.is_file():
                frames.append((rel_posix, src))
    return frames


def _load_pack_manifest(manifest_path: Path) -> dict[str, dict[str, Any]]:
    if not manifest_path.is_file():
        return {}
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        return dict(data.get("episodes", {}))
    except Exception:
        return {}


def _next_shard_index(out_dirs: Sequence[Path], prefix: str) -> int:
    max_idx = -1
    for out_dir in out_dirs:
        if not out_dir.is_dir():
            continue
        for path in out_dir.glob(f"{prefix}_*.tar"):
            stem = path.stem
            suffix = stem[len(prefix) + 1 :]
            if suffix.isdigit():
                max_idx = max(max_idx, int(suffix))
    return max_idx + 1


def pack_episodes_to_tars(
    *,
    db: FlywheelDB,
    cfg: FlywheelConfig | None = None,
    out_dir: Path,
    prefix: str = "episodes",
    statuses: tuple[str, ...] | None = None,
    genres: tuple[str, ...] | None = None,
    episode_ids: tuple[str, ...] | None = None,
    max_shard_mb: int = 512,
    skip_existing_manifest: bool = True,
    existing_tars_dir: Path | None = None,
) -> dict[str, Any]:
    """Pack filtered DB episodes (manifest.json + frames) into size-bounded TAR shards."""
    del cfg
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    check_dirs: list[Path] = [target_dir]
    if existing_tars_dir is not None:
        ext_dir = Path(existing_tars_dir)
        if ext_dir.resolve() != target_dir.resolve():
            check_dirs.append(ext_dir)
    manifest_path = target_dir / f"{prefix}_packed_manifest.json"
    packed_manifest = _load_pack_manifest(manifest_path) if skip_existing_manifest else {}

    with db.connect() as conn:
        clauses: list[str] = []
        params: list[Any] = []
        if statuses:
            clauses.append(f"status IN ({','.join('?' for _ in statuses)})")
            params.extend(statuses)
        if genres:
            clauses.append(f"genre IN ({','.join('?' for _ in genres)})")
            params.extend(genres)
        if episode_ids:
            clauses.append(f"episode_id IN ({','.join('?' for _ in episode_ids)})")
            params.extend(episode_ids)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = conn.execute(
            f"SELECT * FROM episodes {where_sql} ORDER BY created_at ASC, episode_id ASC",
            params,
        ).fetchall()
    episodes = [dict(r) for r in rows]

    shard_limit_bytes = max(1, int(max_shard_mb)) * 1024 * 1024
    shard_idx = _next_shard_index(check_dirs, prefix) if skip_existing_manifest else 0

    current_tar_path: Path | None = None
    current_tmp_path: Path | None = None
    current_tf: tarfile.TarFile | None = None
    current_bytes = 0
    current_episodes = 0

    tar_paths: list[str] = []
    episodes_packed = 0
    episodes_skipped = 0
    events_packed = 0
    frames_packed = 0
    missing_frames = 0

    def _open_new_shard() -> None:
        nonlocal shard_idx, current_tar_path, current_tmp_path, current_tf, current_bytes, current_episodes
        current_tar_path = target_dir / f"{prefix}_{shard_idx:03d}.tar"
        shard_idx += 1
        current_tmp_path, current_tf = _atomic_tar_begin(current_tar_path)
        current_bytes = 0
        current_episodes = 0

    def _close_current_shard() -> None:
        nonlocal current_tar_path, current_tmp_path, current_tf, current_bytes, current_episodes
        if current_tf is None or current_tmp_path is None or current_tar_path is None:
            return
        _atomic_tar_commit(current_tmp_path, current_tar_path, current_tf)
        tar_paths.append(str(current_tar_path))
        current_tar_path = None
        current_tmp_path = None
        current_tf = None
        current_bytes = 0
        current_episodes = 0

    try:
        for ep in episodes:
            ep_id = str(ep["episode_id"])
            prev = packed_manifest.get(ep_id)
            if (
                skip_existing_manifest
                and prev is not None
                and prev.get("updated_at") == ep.get("updated_at")
                and prev.get("status") == ep.get("status")
                and prev.get("tar")
                and any((d / str(prev["tar"])).is_file() for d in check_dirs)
            ):
                episodes_skipped += 1
                continue

            events = db.get_episode_events(ep_id)
            manifest_obj = _build_episode_manifest(ep, events)
            manifest_bytes = json.dumps(manifest_obj, ensure_ascii=False, indent=2).encode("utf-8")

            raw_dir = Path(ep["raw_dir"])
            frames = _collect_episode_frames(raw_dir, manifest_obj["events"])
            unique_expected = {
                ev[key]
                for ev in manifest_obj["events"]
                for key in ("frame_before", "frame_after")
            }
            missing_frames += max(0, len(unique_expected) - len(frames))

            ep_est_bytes = len(manifest_bytes) + 1024 + sum(p.stat().st_size + 512 for _, p in frames)
            if current_tf is not None and current_episodes > 0 and (current_bytes + ep_est_bytes > shard_limit_bytes):
                _close_current_shard()
            if current_tf is None:
                _open_new_shard()

            assert current_tf is not None and current_tar_path is not None
            info = tarfile.TarInfo(name=f"episodes/{ep_id}/manifest.json")
            info.size = len(manifest_bytes)
            current_tf.addfile(info, io.BytesIO(manifest_bytes))

            for rel_posix, src_path in frames:
                current_tf.add(
                    src_path,
                    arcname=f"episodes/{ep_id}/{rel_posix}",
                    recursive=False,
                )
                frames_packed += 1

            current_bytes += ep_est_bytes
            current_episodes += 1
            episodes_packed += 1
            events_packed += len(manifest_obj["events"])
            packed_manifest[ep_id] = {
                "updated_at": ep.get("updated_at"),
                "status": ep.get("status"),
                "tar": current_tar_path.name,
            }

        _close_current_shard()
    except Exception:
        if current_tf is not None:
            try:
                current_tf.close()
            except Exception:
                pass
        if current_tmp_path is not None and current_tmp_path.exists():
            current_tmp_path.unlink()
        raise

    manifest_tmp = manifest_path.with_name(f"{manifest_path.name}.tmp")
    manifest_tmp.write_text(
        json.dumps({"episodes": packed_manifest, "updated_at": utc_now_iso()}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(manifest_tmp, manifest_path)

    return {
        "out_dir": str(target_dir),
        "prefix": prefix,
        "tar_files": tar_paths,
        "episodes_considered": len(episodes),
        "episodes_packed": episodes_packed,
        "episodes_skipped": episodes_skipped,
        "events_packed": events_packed,
        "frames_packed": frames_packed,
        "missing_frames": missing_frames,
    }


def _expand_tar_inputs(tar_paths: Sequence[Path]) -> list[Path]:
    resolved: list[Path] = []
    seen: set[Path] = set()
    for item in tar_paths:
        p = Path(item)
        candidates = sorted(p.glob("*.tar")) if p.is_dir() else [p]
        for c in candidates:
            rc = c.resolve()
            if rc not in seen:
                if not c.is_file():
                    raise FileNotFoundError(f"TAR archive not found: {c}")
                seen.add(rc)
                resolved.append(c)
    return resolved


def _extract_episode_files_from_tar(
    tf: tarfile.TarFile,
    manifests: dict[str, dict[str, Any]],
    frame_members: dict[str, list[tuple[str, tarfile.TarInfo]]],
    raw_targets: dict[str, Path],
) -> int:
    frames_written = 0
    for ep_id, manifest in manifests.items():
        target_dir = raw_targets[ep_id]
        target_dir.mkdir(parents=True, exist_ok=True)
        for rel_posix, member in frame_members.get(ep_id, []):
            dst = target_dir / Path(*PurePosixPath(rel_posix).parts)
            dst.parent.mkdir(parents=True, exist_ok=True)
            src_stream = tf.extractfile(member)
            if src_stream is None:
                continue
            with src_stream, dst.open("wb") as out_f:
                out_f.write(src_stream.read())
            frames_written += 1

        manifest_copy = dict(manifest)
        (target_dir / "manifest.json").write_text(
            json.dumps(manifest_copy, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return frames_written


def _restore_episode_state(
    *,
    db: FlywheelDB,
    manifest: dict[str, Any],
    raw_dir: Path,
    overwrite_existing: bool,
) -> tuple[bool, int]:
    ep = manifest["episode"]
    events = manifest["events"]
    ep_id = str(ep["episode_id"])
    source_ref = ep.get("source_ref")

    with db.connect() as conn:
        existing_by_id = conn.execute(
            "SELECT episode_id FROM episodes WHERE episode_id = ?", (ep_id,)
        ).fetchone()
        existing_by_ref = (
            conn.execute("SELECT episode_id FROM episodes WHERE source_ref = ?", (source_ref,)).fetchone()
            if source_ref
            else None
        )
        if existing_by_id or existing_by_ref:
            if not overwrite_existing:
                return False, 0
            conn.execute("BEGIN IMMEDIATE")
            try:
                if existing_by_id:
                    conn.execute("DELETE FROM jobs WHERE kind = 'annotate_episode' AND ref_id = ?", (ep_id,))
                    conn.execute("DELETE FROM episodes WHERE episode_id = ?", (ep_id,))
                if existing_by_ref and existing_by_ref["episode_id"] != ep_id:
                    old_id = existing_by_ref["episode_id"]
                    conn.execute("DELETE FROM jobs WHERE kind = 'annotate_episode' AND ref_id = ?", (old_id,))
                    conn.execute("DELETE FROM episodes WHERE episode_id = ?", (old_id,))
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    need_annotate = ep["status"] in ("raw", "failed")
    inserted = db.upsert_episode_with_events(
        episode_id=ep_id,
        source=str(ep["source"]),
        genre=str(ep["genre"]),
        game_id=str(ep["game_id"]),
        raw_dir=str(raw_dir),
        source_ref=str(source_ref) if source_ref else f"tar:{ep_id}",
        meta=dict(ep.get("meta") or {}),
        events=events,
        enqueue_annotate=need_annotate,
    )
    if not inserted:
        return False, 0

    with db.connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        try:
            for ev in events:
                conn.execute(
                    """
                    UPDATE events
                    SET step_mode = ?,
                        thought_text = ?,
                        expected_outcome = ?,
                        observed_outcome = ?,
                        tags_json = ?,
                        confidence = ?,
                        verify_status = ?,
                        verify_reasons_json = ?,
                        human_review_status = ?,
                        teacher_model = ?,
                        action_dsl = ?,
                        annotated_at = ?
                    WHERE episode_id = ? AND seq = ?
                    """,
                    (
                        str(ev.get("step_mode") or "instant"),
                        ev.get("thought_text"),
                        ev.get("expected_outcome"),
                        ev.get("observed_outcome"),
                        json.dumps(ev.get("tags") or [], ensure_ascii=False),
                        ev.get("confidence"),
                        str(ev.get("verify_status") or "pending"),
                        json.dumps(ev.get("verify_reasons") or [], ensure_ascii=False),
                        ev.get("human_review_status"),
                        ev.get("teacher_model"),
                        str(ev["action_dsl"]),
                        ev.get("annotated_at"),
                        ep_id,
                        int(ev["seq"]),
                    ),
                )
            conn.execute(
                """
                UPDATE episodes
                SET status = ?,
                    frame_count = ?,
                    event_count = ?,
                    think_count = ?,
                    quality_score = ?,
                    error_msg = ?,
                    created_at = COALESCE(?, created_at),
                    updated_at = COALESCE(?, updated_at)
                WHERE episode_id = ?
                """,
                (
                    str(ep["status"]),
                    int(ep.get("frame_count") or 0),
                    int(ep.get("event_count") or len(events)),
                    int(ep.get("think_count") or 0),
                    ep.get("quality_score"),
                    ep.get("error_msg"),
                    ep.get("created_at"),
                    ep.get("updated_at"),
                    ep_id,
                ),
            )
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise

    missing = 0
    for ev in events:
        for key in ("frame_before", "frame_after"):
            p = raw_dir / Path(*PurePosixPath(ev[key]).parts)
            if not p.is_file():
                missing += 1
    return True, missing


def unpack_episode_tars(
    *,
    tar_paths: Sequence[Path],
    db: FlywheelDB,
    cfg: FlywheelConfig,
    overwrite_existing: bool = False,
) -> dict[str, Any]:
    """Unpack one or more episode TAR shards into `cfg.raw_episodes_dir` and register them in `db`."""
    cfg.ensure_dirs()
    resolved_tars = _expand_tar_inputs(tar_paths)
    tars_processed = 0
    episodes_restored = 0
    episodes_skipped = 0
    events_restored = 0
    frames_written = 0
    missing_frames = 0

    for tar_path in resolved_tars:
        tars_processed += 1
        manifests: dict[str, dict[str, Any]] = {}
        frame_members: dict[str, list[tuple[str, tarfile.TarInfo]]] = {}

        with tarfile.open(tar_path, "r") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                norm = _normalize_rel_posix(member.name)
                parts = PurePosixPath(norm).parts
                if len(parts) < 3 or parts[0] != "episodes":
                    continue
                ep_id = parts[1]
                rel_inside = "/".join(parts[2:])
                if rel_inside == "manifest.json":
                    stream = tf.extractfile(member)
                    if stream is not None:
                        with stream:
                            manifests[ep_id] = json.loads(stream.read().decode("utf-8"))
                else:
                    frame_members.setdefault(ep_id, []).append((rel_inside, member))

            raw_targets: dict[str, Path] = {}
            restore_queue: list[str] = []
            for ep_id, manifest in manifests.items():
                ep = manifest["episode"]
                source_ref = ep.get("source_ref")
                exists = (db.get_episode(ep_id) is not None) or (
                    bool(source_ref) and db.has_source_ref(str(source_ref))
                )
                if exists and not overwrite_existing:
                    episodes_skipped += 1
                    continue
                raw_dir = cfg.raw_episodes_dir / str(ep["genre"]) / str(ep["game_id"]) / ep_id
                raw_targets[ep_id] = raw_dir
                restore_queue.append(ep_id)

            extract_manifests = {ep_id: manifests[ep_id] for ep_id in restore_queue}
            frames_written += _extract_episode_files_from_tar(
                tf, extract_manifests, frame_members, raw_targets
            )

        for ep_id in restore_queue:
            restored, miss = _restore_episode_state(
                db=db,
                manifest=manifests[ep_id],
                raw_dir=raw_targets[ep_id],
                overwrite_existing=overwrite_existing,
            )
            if restored:
                episodes_restored += 1
                events_restored += len(manifests[ep_id]["events"])
                missing_frames += miss
            else:
                episodes_skipped += 1

    return {
        "tars_processed": tars_processed,
        "episodes_restored": episodes_restored,
        "episodes_skipped": episodes_skipped,
        "events_restored": events_restored,
        "frames_written": frames_written,
        "missing_frames": missing_frames,
    }
