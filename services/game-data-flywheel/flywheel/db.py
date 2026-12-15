"""SQLite WAL state store for episodes, events, harvest cursors, and worker jobs."""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS episodes (
    episode_id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    genre TEXT NOT NULL,
    game_id TEXT NOT NULL,
    raw_dir TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'raw',
    frame_count INTEGER NOT NULL DEFAULT 0,
    event_count INTEGER NOT NULL DEFAULT 0,
    think_count INTEGER NOT NULL DEFAULT 0,
    quality_score REAL,
    source_ref TEXT UNIQUE,
    meta_json TEXT NOT NULL DEFAULT '{}',
    error_msg TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    episode_id TEXT NOT NULL REFERENCES episodes(episode_id) ON DELETE CASCADE,
    seq INTEGER NOT NULL,
    ts_ms INTEGER NOT NULL,
    frame_before TEXT NOT NULL,
    frame_mid TEXT,
    frame_after TEXT NOT NULL,
    action_dsl TEXT NOT NULL,
    screen_diff REAL NOT NULL DEFAULT 0.0,
    step_mode TEXT NOT NULL DEFAULT 'instant',
    thought_text TEXT,
    expected_outcome TEXT,
    observed_outcome TEXT,
    ocr_text TEXT,
    tags_json TEXT NOT NULL DEFAULT '[]',
    confidence REAL,
    verify_status TEXT NOT NULL DEFAULT 'pending',
    verify_reasons_json TEXT NOT NULL DEFAULT '[]',
    human_review_status TEXT,
    teacher_model TEXT,
    annotated_at TEXT,
    UNIQUE(episode_id, seq)
);

CREATE TABLE IF NOT EXISTS harvest_cursors (
    cursor_key TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    status TEXT NOT NULL,
    meta_json TEXT NOT NULL DEFAULT '{}',
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS jobs (
    job_id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,
    ref_id TEXT NOT NULL,
    payload_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'pending',
    attempts INTEGER NOT NULL DEFAULT 0,
    worker_id TEXT,
    lease_until REAL,
    last_error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(kind, ref_id)
);

CREATE INDEX IF NOT EXISTS idx_episodes_status_genre ON episodes(status, genre);
CREATE INDEX IF NOT EXISTS idx_events_episode_seq ON events(episode_id, seq);
CREATE INDEX IF NOT EXISTS idx_events_verify_status ON events(verify_status, step_mode);
CREATE INDEX IF NOT EXISTS idx_jobs_status_kind ON jobs(status, kind, lease_until);
"""


class FlywheelDB:
    """Thread-safe SQLite WAL repository wrapper."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA busy_timeout=10000;")
            conn.execute("PRAGMA foreign_keys=ON;")
            yield conn
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(SCHEMA_SQL)
            # Idempotent lightweight migration for pre-v2 SQLite databases.
            cols = {
                str(r["name"])
                for r in conn.execute("PRAGMA table_info(events)").fetchall()
            }
            if "frame_mid" not in cols:
                conn.execute("ALTER TABLE events ADD COLUMN frame_mid TEXT")
            if "ocr_text" not in cols:
                conn.execute("ALTER TABLE events ADD COLUMN ocr_text TEXT")

    def has_source_ref(self, source_ref: str) -> bool:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM episodes WHERE source_ref = ? LIMIT 1", (source_ref,)
            ).fetchone()
            return row is not None

    def upsert_episode_with_events(
        self,
        *,
        episode_id: str,
        source: str,
        genre: str,
        game_id: str,
        raw_dir: str,
        source_ref: str,
        meta: dict[str, Any],
        events: list[dict[str, Any]],
        enqueue_annotate: bool = True,
    ) -> bool:
        """Insert episode + events idempotently by source_ref. Returns True if newly inserted."""
        now = utc_now_iso()
        frame_names = set()
        for ev in events:
            frame_names.add(ev["frame_before"])
            if ev.get("frame_mid"):
                frame_names.add(ev["frame_mid"])
            frame_names.add(ev["frame_after"])

        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                existing = conn.execute(
                    "SELECT episode_id FROM episodes WHERE source_ref = ?", (source_ref,)
                ).fetchone()
                if existing is not None:
                    conn.execute("ROLLBACK")
                    return False

                conn.execute(
                    """
                    INSERT INTO episodes (
                        episode_id, source, genre, game_id, raw_dir, status,
                        frame_count, event_count, think_count, source_ref,
                        meta_json, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, 'raw', ?, ?, 0, ?, ?, ?, ?)
                    """,
                    (
                        episode_id,
                        source,
                        genre,
                        game_id,
                        raw_dir,
                        len(frame_names),
                        len(events),
                        source_ref,
                        json.dumps(meta, ensure_ascii=False),
                        now,
                        now,
                    ),
                )
                for ev in events:
                    conn.execute(
                        """
                        INSERT INTO events (
                            episode_id, seq, ts_ms, frame_before, frame_mid, frame_after,
                            action_dsl, screen_diff, step_mode, ocr_text, tags_json, verify_status
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending')
                        """,
                        (
                            episode_id,
                            int(ev["seq"]),
                            int(ev["ts_ms"]),
                            ev["frame_before"],
                            ev.get("frame_mid"),
                            ev["frame_after"],
                            ev["action_dsl"],
                            float(ev.get("screen_diff", 0.0)),
                            ev.get("step_mode", "instant"),
                            ev.get("ocr_text"),
                            json.dumps(ev.get("tags", []), ensure_ascii=False),
                        ),
                    )
                if enqueue_annotate:
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO jobs (
                            kind, ref_id, payload_json, status, created_at, updated_at
                        ) VALUES ('annotate_episode', ?, ?, 'pending', ?, ?)
                        """,
                        (episode_id, json.dumps({"episode_id": episode_id}), now, now),
                    )
                conn.execute("COMMIT")
                return True
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def get_cursor(self, cursor_key: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM harvest_cursors WHERE cursor_key = ?", (cursor_key,)
            ).fetchone()
            return dict(row) if row else None

    def set_cursor(
        self, cursor_key: str, source: str, status: str, meta: dict[str, Any] | None = None
    ) -> None:
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO harvest_cursors (cursor_key, source, status, meta_json, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(cursor_key) DO UPDATE SET
                    status = excluded.status,
                    meta_json = excluded.meta_json,
                    updated_at = excluded.updated_at
                """,
                (cursor_key, source, status, json.dumps(meta or {}, ensure_ascii=False), now),
            )

    def enqueue_job(self, kind: str, ref_id: str, payload: dict[str, Any] | None = None) -> None:
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO jobs (kind, ref_id, payload_json, status, created_at, updated_at)
                VALUES (?, ?, ?, 'pending', ?, ?)
                """,
                (kind, ref_id, json.dumps(payload or {}, ensure_ascii=False), now, now),
            )

    def claim_next_job(
        self, kind: str, worker_id: str, lease_seconds: int = 300
    ) -> dict[str, Any] | None:
        now_ts = time.time()
        now_iso = utc_now_iso()
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    """
                    SELECT * FROM jobs
                    WHERE kind = ?
                      AND (status = 'pending' OR (status = 'running' AND lease_until < ?))
                    ORDER BY job_id ASC
                    LIMIT 1
                    """,
                    (kind, now_ts),
                ).fetchone()
                if row is None:
                    conn.execute("ROLLBACK")
                    return None
                conn.execute(
                    """
                    UPDATE jobs
                    SET status = 'running',
                        attempts = attempts + 1,
                        worker_id = ?,
                        lease_until = ?,
                        updated_at = ?
                    WHERE job_id = ?
                    """,
                    (worker_id, now_ts + lease_seconds, now_iso, row["job_id"]),
                )
                conn.execute("COMMIT")
                updated = dict(row)
                updated["status"] = "running"
                updated["attempts"] = row["attempts"] + 1
                updated["worker_id"] = worker_id
                return updated
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def renew_job_lease(self, job_id: int, lease_seconds: int = 300) -> None:
        with self.connect() as conn:
            conn.execute(
                "UPDATE jobs SET lease_until = ?, updated_at = ? WHERE job_id = ?",
                (time.time() + lease_seconds, utc_now_iso(), job_id),
            )

    def complete_job(self, job_id: int) -> None:
        with self.connect() as conn:
            conn.execute(
                "UPDATE jobs SET status = 'done', lease_until = NULL, updated_at = ? WHERE job_id = ?",
                (utc_now_iso(), job_id),
            )

    def fail_job(self, job_id: int, error: str, max_attempts: int = 3) -> None:
        now = utc_now_iso()
        with self.connect() as conn:
            row = conn.execute("SELECT attempts FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            attempts = row["attempts"] if row else max_attempts
            new_status = "failed" if attempts >= max_attempts else "pending"
            conn.execute(
                """
                UPDATE jobs
                SET status = ?, lease_until = NULL, last_error = ?, updated_at = ?
                WHERE job_id = ?
                """,
                (new_status, error[:1000], now, job_id),
            )

    def get_episode(self, episode_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM episodes WHERE episode_id = ?", (episode_id,)
            ).fetchone()
            return dict(row) if row else None

    def get_episode_events(self, episode_id: str) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM events WHERE episode_id = ? ORDER BY seq ASC", (episode_id,)
            ).fetchall()
            return [dict(r) for r in rows]

    def list_episodes(self, status: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        with self.connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM episodes WHERE status = ? ORDER BY created_at ASC LIMIT ?",
                    (status, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM episodes ORDER BY created_at ASC LIMIT ?", (limit,)
                ).fetchall()
            return [dict(r) for r in rows]

    def update_event_annotation(
        self,
        *,
        event_id: int,
        step_mode: str | None = None,
        thought_text: str | None = None,
        expected_outcome: str | None = None,
        observed_outcome: str | None = None,
        ocr_text: str | None = None,
        tags: list[str] | None = None,
        confidence: float | None = None,
        teacher_model: str | None = None,
        action_dsl: str | None = None,
        annotated_at: str | None = None,
    ) -> None:
        fields: list[str] = []
        values: list[Any] = []
        if step_mode is not None:
            fields.append("step_mode = ?")
            values.append(step_mode)
        if thought_text is not None:
            fields.append("thought_text = ?")
            values.append(thought_text)
        if expected_outcome is not None:
            fields.append("expected_outcome = ?")
            values.append(expected_outcome)
        if observed_outcome is not None:
            fields.append("observed_outcome = ?")
            values.append(observed_outcome)
        if ocr_text is not None:
            fields.append("ocr_text = ?")
            values.append(ocr_text)
        if tags is not None:
            fields.append("tags_json = ?")
            values.append(json.dumps(tags, ensure_ascii=False))
        if confidence is not None:
            fields.append("confidence = ?")
            values.append(float(confidence))
        if teacher_model is not None:
            fields.append("teacher_model = ?")
            values.append(teacher_model)
        if action_dsl is not None:
            fields.append("action_dsl = ?")
            values.append(action_dsl)
        if annotated_at is not None:
            fields.append("annotated_at = ?")
            values.append(annotated_at)
        if not fields:
            return
        values.append(event_id)
        with self.connect() as conn:
            conn.execute(f"UPDATE events SET {', '.join(fields)} WHERE id = ?", values)

    def update_event_verification(
        self,
        *,
        event_id: int,
        verify_status: str,
        reasons: list[str],
        human_review_status: str | None = None,
    ) -> None:
        with self.connect() as conn:
            if human_review_status is not None:
                conn.execute(
                    """
                    UPDATE events
                    SET verify_status = ?, verify_reasons_json = ?, human_review_status = ?
                    WHERE id = ?
                    """,
                    (
                        verify_status,
                        json.dumps(reasons, ensure_ascii=False),
                        human_review_status,
                        event_id,
                    ),
                )
            else:
                conn.execute(
                    "UPDATE events SET verify_status = ?, verify_reasons_json = ? WHERE id = ?",
                    (verify_status, json.dumps(reasons, ensure_ascii=False), event_id),
                )

    def update_episode_meta(self, *, episode_id: str, meta: dict[str, Any]) -> None:
        with self.connect() as conn:
            conn.execute(
                "UPDATE episodes SET meta_json = ?, updated_at = ? WHERE episode_id = ?",
                (json.dumps(meta, ensure_ascii=False), utc_now_iso(), episode_id),
            )

    def update_episode_status(
        self,
        *,
        episode_id: str,
        status: str,
        think_count: int | None = None,
        quality_score: float | None = None,
        error_msg: str | None = None,
    ) -> None:
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                """
                UPDATE episodes
                SET status = ?,
                    think_count = COALESCE(?, think_count),
                    quality_score = COALESCE(?, quality_score),
                    error_msg = ?,
                    updated_at = ?
                WHERE episode_id = ?
                """,
                (status, think_count, quality_score, error_msg, now, episode_id),
            )

    def query_dashboard_candidates(
        self,
        statuses: tuple[str, ...] = ("warn", "pass"),
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        placeholders = ",".join("?" for _ in statuses)
        with self.connect() as conn:
            rows = conn.execute(
                f"""
                SELECT ev.*, ep.source, ep.genre, ep.game_id, ep.raw_dir, ep.meta_json
                FROM events ev
                JOIN episodes ep ON ev.episode_id = ep.episode_id
                WHERE ev.verify_status IN ({placeholders})
                ORDER BY
                    CASE ev.verify_status WHEN 'warn' THEN 0 ELSE 1 END,
                    CASE ev.step_mode WHEN 'think' THEN 0 ELSE 1 END,
                    ev.id ASC
                LIMIT ?
                """,
                (*statuses, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def sync_human_review(
        self, episode_id: str, seq: int, human_status: str, reason: str
    ) -> bool:
        new_verify = "pass" if human_status == "pass" else "reject"
        with self.connect() as conn:
            cur = conn.execute(
                """
                UPDATE events
                SET human_review_status = ?,
                    verify_status = ?,
                    verify_reasons_json = ?
                WHERE episode_id = ? AND seq = ?
                """,
                (
                    human_status,
                    new_verify,
                    json.dumps([reason], ensure_ascii=False),
                    episode_id,
                    seq,
                ),
            )
            return cur.rowcount > 0

    def get_stats(self) -> dict[str, Any]:
        with self.connect() as conn:
            ep_total = conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0]
            ev_total = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
            by_genre = {
                r[0]: r[1]
                for r in conn.execute("SELECT genre, COUNT(*) FROM episodes GROUP BY genre")
            }
            by_source = {
                r[0]: r[1]
                for r in conn.execute("SELECT source, COUNT(*) FROM episodes GROUP BY source")
            }
            by_ep_status = {
                r[0]: r[1]
                for r in conn.execute("SELECT status, COUNT(*) FROM episodes GROUP BY status")
            }
            by_verify = {
                r[0]: r[1]
                for r in conn.execute(
                    "SELECT verify_status, COUNT(*) FROM events GROUP BY verify_status"
                )
            }
            by_mode = {
                r[0]: r[1]
                for r in conn.execute("SELECT step_mode, COUNT(*) FROM events GROUP BY step_mode")
            }
            by_jobs = {
                r[0]: r[1]
                for r in conn.execute("SELECT status, COUNT(*) FROM jobs GROUP BY status")
            }
            return {
                "episodes_total": ep_total,
                "events_total": ev_total,
                "episodes_by_genre": by_genre,
                "episodes_by_source": by_source,
                "episodes_by_status": by_ep_status,
                "events_by_verify_status": by_verify,
                "events_by_step_mode": by_mode,
                "jobs_by_status": by_jobs,
            }
