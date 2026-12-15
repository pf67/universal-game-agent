#!/usr/bin/env python3
"""Resumable Channel 3b v2 Batch Pipeline for V4.5 (v3.2) Pure-Atomic Pixel Dataset.

Collects stratified Arknights (`BV1St4y1M7JT`) & Hearthstone Tournament OB (`BV1bdxt6fEyW`)
winning trajectories into an isolated FlywheelDB, runs multi-model batched `opencode-gemini`
hindsight annotation (ZERO local GPU :18080 impact), performs idle-aware concurrency=1
RapidOCR `:18082` text backfill, and exports `coord_space='pixel'` `v3.2` JSONLs with
strict M6 outcome gating, OB anti-leak masking, and action-mix anti-bias quotas.
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import av
import httpx
from PIL import Image

SERVICE_DIR = Path(__file__).resolve().parent.parent
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from flywheel.annotator.hindsight import (  # noqa: E402
    HindsightResult,
    build_hindsight_messages,
    parse_hindsight_response,
)
from flywheel.annotator.idle_guard import check_local_gpu_idle  # noqa: E402
from flywheel.annotator.quality_gate import evaluate_episode_quality  # noqa: E402
from flywheel.annotator.segmenter import classify_episode_steps  # noqa: E402
from flywheel.annotator.teacher_client import OpenCodeTeacherClient, encode_image_data_url  # noqa: E402
from flywheel.annotator.worker import _parse_batched_hindsight_items, annotate_episode_batched  # noqa: E402
from flywheel.collectors.bilibili_harvester import (  # noqa: E402
    BilibiliPageInfo,
    fetch_bilibili_video_metadata,
    format_seconds_hms,
    harvest_bilibili_video,
)
from flywheel.collectors.walkthrough_extractor import extract_walkthrough_video  # noqa: E402
from flywheel.config import FlywheelConfig, load_whitelist_profiles  # noqa: E402
from flywheel.db import FlywheelDB, utc_now_iso  # noqa: E402
from flywheel.exporter.atomic_sft_packer import (  # noqa: E402
    audit_atomic_sample_m2_6,
    export_walkthrough_db_to_atomic_v32,
)

DEFAULT_BATCH_ROOT = Path(r"G:\AI\airi\tmp\game-data-flywheel\channel3b_v2_v45_batch")
AK_BVID = "BV1St4y1M7JT"
HS_BVID = "BV1bdxt6fEyW"

# Chapter stratification targets matching architecture spec:
# ch0_2: 20%, ch3_5: 35%, ch6_7: 25%, ch8_plus: 20%
AK_STRATA_RATIOS = {
    "ch0_2": 0.20,
    "ch3_5": 0.35,
    "ch6_7": 0.25,
    "ch8_plus": 0.20,
}

OPENCODE_WORKERS_MODELS = [
    ("google-ai-plan/gemini-4-neon", ("google-ai-plan/gemini-4-hydrogen", "google-ai-plan/gemini-4-carbon")),
    ("google-ai-plan/gemini-4-hydrogen", ("google-ai-plan/gemini-4-neon", "google-ai-plan/gemini-4-carbon")),
    ("google-ai-plan/gemini-4-carbon", ("google-ai-plan/gemini-4-neon", "google-ai-plan/gemini-4-hydrogen")),
    ("google-ai-plan/gemini-4-neon", ("google-ai-plan/gemini-4-carbon", "google-ai-plan/gemini-4-hydrogen")),
    ("google-ai-plan/gemini-4-hydrogen", ("google-ai-plan/gemini-4-carbon", "google-ai-plan/gemini-4-neon")),
    ("google-ai-plan/gemini-4-neon", ("google-ai-plan/gemini-4-hydrogen", "google-ai-plan/gemini-4-carbon")),
]


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def _classify_ak_stratum(part_title: str) -> str | None:
    m = re.match(r"^(?:H|JT|M|R|S)?(\d+)-", part_title.strip(), re.I)
    if not m:
        m = re.search(r"(\d+)-\d+", part_title)
    if not m:
        return None
    ch = int(m.group(1))
    if ch <= 2:
        return "ch0_2"
    if ch <= 5:
        return "ch3_5"
    if ch <= 7:
        return "ch6_7"
    return "ch8_plus"


def build_stratified_ak_plan(
    pages: list[BilibiliPageInfo],
    *,
    primary_total: int = 36,
    reserve_total: int = 24,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Select chapter-stratified Arknights stages evenly across Ch0-2, Ch3-5, Ch6-7, Ch8+."""
    buckets: dict[str, list[BilibiliPageInfo]] = {k: [] for k in AK_STRATA_RATIOS}
    for p in pages:
        # Exclude compilations (> 720s, e.g. s5-1~9) and ultra-short 0-1/0-2 tutorials (< 75s)
        if p.duration_sec < 75 or p.duration_sec > 720:
            continue
        if "~" in p.part_title:
            continue
        st = _classify_ak_stratum(p.part_title)
        if st:
            buckets[st].append(p)

    def _pick_evenly(items: list[BilibiliPageInfo], k: int) -> list[BilibiliPageInfo]:
        if k <= 0 or not items:
            return []
        if len(items) <= k:
            return list(items)
        step = (len(items) - 1) / float(max(1, k - 1))
        chosen_idx = sorted({int(round(i * step)) for i in range(k)})
        return [items[i] for i in chosen_idx]

    primary: list[dict[str, Any]] = []
    reserve: list[dict[str, Any]] = []
    primary_pages_set: set[int] = set()

    for st, ratio in AK_STRATA_RATIOS.items():
        k_prim = max(1, int(round(primary_total * ratio)))
        picked = _pick_evenly(buckets[st], k_prim)
        for p in picked:
            primary_pages_set.add(p.page)
            primary.append(
                {
                    "page": p.page,
                    "part_title": p.part_title,
                    "duration_sec": int(p.duration_sec),
                    "stratum": st,
                }
            )
        remaining = [p for p in buckets[st] if p.page not in primary_pages_set]
        k_res = max(1, int(round(reserve_total * ratio)))
        for p in _pick_evenly(remaining, k_res):
            reserve.append(
                {
                    "page": p.page,
                    "part_title": p.part_title,
                    "duration_sec": int(p.duration_sec),
                    "stratum": st,
                }
            )
    return primary, reserve


def _verify_hs_end_outcome_via_vlm(
    mp4_path: Path,
    *,
    work_dir: Path,
    teacher: OpenCodeTeacherClient,
) -> tuple[str, str]:
    """Fallback verifier for Hearthstone concede/early-cut endings using 3 unmasked tail frames."""
    tail_dir = work_dir / "_hs_outcome_tail"
    tail_dir.mkdir(parents=True, exist_ok=True)
    frames: list[tuple[float, Any]] = []
    with av.open(str(mp4_path)) as c:
        st = c.streams.video[0]
        tb = float(st.time_base)
        dur = float(st.duration * tb) if st.duration else 0.0
        # Grab frames in the final 16s at 0.5fps
        min_s = max(0.0, dur - 18.0) if dur > 20.0 else 0.0
        last_s = -999.0
        for fr in c.decode(video=0):
            s = float((fr.pts or 0) * tb)
            if s >= min_s and (s - last_s) >= 2.0:
                frames.append((s, fr.to_ndarray(format="rgb24")))
                last_s = s
    if not frames:
        return "truncated", "no_tail_frames"

    # Pick 3 representative tail frames: [early tail, near end, final broadcast cutaway]
    picks = [frames[0], frames[len(frames) // 2], frames[-1]]
    content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                "这是2026《炉石传说》黄金公开赛转播小局结束前的最后3帧画面（左侧上方选手摄像头=上方英雄/对手，左侧下方选手摄像头=下方英雄/我方第一视角）。\n"
                "请判断本小局究竟是谁赢了：\n"
                "- 如果**上方敌方英雄爆炸**、或赛后 `WINNER` 名牌显示的是**左侧下方选手**、或右侧比分栏**下方选手分数+1**，输出 `bottom_win`；\n"
                "- 如果**下方我方英雄爆炸**、或赛后 `WINNER` 名牌显示的是**左侧上方选手**、或右侧比分栏**上方选手分数+1**，输出 `bottom_loss`；\n"
                "- 如果画面仍在对局中段且完全看不到胜负结果，输出 `truncated`。\n"
                '只输出合法 JSON: {"result": "bottom_win|bottom_loss|truncated", "reason": "不超过40字中文依据"}'
            ),
        }
    ]
    for idx, (_s, arr) in enumerate(picks):
        p = tail_dir / f"{mp4_path.stem}_tail_{idx}.jpg"
        Image.fromarray(arr).resize((640, 360), Image.Resampling.BILINEAR).save(p, quality=85)
        content.append({"type": "image_url", "image_url": {"url": encode_image_data_url(p)}})

    try:
        raw = teacher.complete(messages=[{"role": "user", "content": content}], max_tokens=200)
        s_i, e_i = raw.find("{"), raw.rfind("}")
        if s_i != -1 and e_i > s_i:
            obj = json.loads(raw[s_i : e_i + 1])
            res = str(obj.get("result") or "truncated").strip().lower()
            reason = str(obj.get("reason") or "")[:80]
            if res == "bottom_win":
                return "win", f"vlm_tail_verified_win:{reason}"
            if res == "bottom_loss":
                return "loss", f"vlm_tail_verified_loss:{reason}"
            return "truncated", f"vlm_tail_truncated:{reason}"
    except Exception as exc:  # noqa: BLE001
        return "truncated", f"vlm_tail_error:{type(exc).__name__}"
    return "truncated", "vlm_tail_unparsed"


def _cleanup_mp4(mp4_path: Path) -> None:
    try:
        if mp4_path.is_file():
            mp4_path.unlink()
    except OSError:
        pass


def _write_live_status(batch_root: Path, phase: str, db: FlywheelDB, extra: dict[str, Any] | None = None) -> None:
    payload = {
        "updated_at": utc_now_iso(),
        "phase": phase,
        "db_progress": count_db_progress(db),
        **(extra or {}),
    }
    try:
        (batch_root / "batch_live_status.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except OSError:
        pass


def _verify_ak_end_outcome_via_vlm(
    mp4_path: Path,
    *,
    work_dir: Path,
    teacher: OpenCodeTeacherClient,
) -> tuple[str, str]:
    """Fallback verifier for Arknights end screen when color heuristic misses custom victory banners."""
    tail_dir = work_dir / "_ak_outcome_tail"
    tail_dir.mkdir(parents=True, exist_ok=True)
    frames: list[tuple[float, Any]] = []
    with av.open(str(mp4_path)) as c:
        st = c.streams.video[0]
        tb = float(st.time_base)
        dur = float(st.duration * tb) if st.duration else 0.0
        min_s = max(0.0, dur - 14.0) if dur > 16.0 else 0.0
        last_s = -999.0
        for fr in c.decode(video=0):
            s = float((fr.pts or 0) * tb)
            if s >= min_s and (s - last_s) >= 2.0:
                frames.append((s, fr.to_ndarray(format="rgb24")))
                last_s = s
    if not frames:
        return "truncated", "no_tail_frames"

    picks = [frames[0], frames[-1]]
    content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                "这是《明日方舟》关卡视频末尾的2张画面。请判断本关是否已经通关胜利：\n"
                "- 看到「行动结束 / MISSION ACCOMPLISHED / MISSION RESULTS / 3星评价 / 作战完成」输出 `win`；\n"
                "- 看到「行动失败 / MISSION FAILED」输出 `loss`；\n"
                "- 若仍在战斗中途看不到结局输出 `truncated`。\n"
                '只输出合法 JSON: {"result": "win|loss|truncated", "reason": "不超过30字"}'
            ),
        }
    ]
    for idx, (_s, arr) in enumerate(picks):
        p = tail_dir / f"{mp4_path.stem}_tail_{idx}.jpg"
        Image.fromarray(arr).resize((640, 360), Image.Resampling.BILINEAR).save(p, quality=85)
        content.append({"type": "image_url", "image_url": {"url": encode_image_data_url(p)}})
    try:
        raw = teacher.complete(messages=[{"role": "user", "content": content}], max_tokens=160)
        s_i, e_i = raw.find("{"), raw.rfind("}")
        if s_i != -1 and e_i > s_i:
            obj = json.loads(raw[s_i : e_i + 1])
            res = str(obj.get("result") or "truncated").strip().lower()
            reason = str(obj.get("reason") or "")[:60]
            if res in ("win", "loss", "truncated"):
                return res, f"vlm_ak_tail_{res}:{reason}"
    except Exception as exc:  # noqa: BLE001
        return "truncated", f"vlm_ak_tail_error:{type(exc).__name__}"
    return "truncated", "vlm_ak_tail_unparsed"


def harvest_and_extract_arknights_item(
    item: dict[str, Any],
    *,
    cfg: FlywheelConfig,
    db: FlywheelDB,
    vlm_verifier: OpenCodeTeacherClient | None = None,
    keep_mp4: bool = False,
) -> dict[str, Any]:
    """Download one Arknights stage page, extract v2 triplets, verify win outcome, clean MP4."""
    page = int(item["page"])
    part_title = str(item["part_title"])
    dur = int(item["duration_sec"])
    stratum = str(item["stratum"])

    # Skip if already extracted in DB
    source_prefix = f"walkthrough:strategy:arknights:{AK_BVID}_p{page:02d}"
    with db.connect() as conn:
        existing = conn.execute(
            "SELECT episode_id, event_count, meta_json FROM episodes WHERE source_ref LIKE ? LIMIT 1",
            (f"{source_prefix}%",),
        ).fetchone()
    if existing is not None:
        return {
            "skipped_existing": True,
            "page": page,
            "part_title": part_title,
            "stratum": stratum,
            "episode_id": existing["episode_id"],
            "events": int(existing["event_count"]),
        }

    clip_range = None
    if dur > 600:
        clip_range = f"{format_seconds_hms(max(0, dur - 540))}-{format_seconds_hms(dur)}"
    else:
        clip_range = f"00:00:00-{format_seconds_hms(dur)}"

    h_res = harvest_bilibili_video(
        url_or_bvid=AK_BVID,
        genre="strategy",
        game_id="arknights",
        cfg=cfg,
        pages=[page],
        clip_range=clip_range,
        view_mode="pov",
        max_height=720,
    )
    mp4 = Path(h_res["clips"][0]["video_file"])
    try:
        ex_res = extract_walkthrough_video(
            video_path=mp4,
            genre="strategy",
            game_id="arknights",
            cfg=cfg,
            db=db,
            enable_v2=True,
            sample_fps=8.0,
        )
        outcome = str(ex_res.get("outcome") or "truncated")
        verify_note = "scene_gate_victory_banner" if outcome == "win" else "unverified"
        if outcome != "win" and vlm_verifier is not None and ex_res.get("episode_ids"):
            outcome, verify_note = _verify_ak_end_outcome_via_vlm(
                mp4, work_dir=cfg.data_root, teacher=vlm_verifier
            )
        is_win = outcome == "win"
        # Attach chapter stratum & verified outcome metadata into episode meta_json
        for ep_id in ex_res.get("episode_ids", []):
            ep = db.get_episode(ep_id)
            if ep:
                meta = json.loads(ep.get("meta_json") or "{}")
                meta["ak_chapter_stratum"] = stratum
                meta["ak_stage_title"] = part_title
                meta["ak_page"] = page
                meta["outcome"] = outcome
                meta["won"] = is_win
                meta["objectiveScore"] = 1.0 if is_win else 0.0
                meta["milestoneAdvanced"] = is_win
                meta["ak_outcome_verifier"] = verify_note
                db.update_episode_meta(episode_id=ep_id, meta=meta)
                ep_meta_path = Path(ep["raw_dir"]) / "meta.json"
                if ep_meta_path.is_file():
                    ep_meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return {
            "skipped_existing": False,
            "page": page,
            "part_title": part_title,
            "stratum": stratum,
            "episodes_created": ex_res.get("episodes_created", 0),
            "events_created": ex_res.get("events_created", 0),
            "outcome": outcome,
            "verify_note": verify_note,
            "episode_ids": ex_res.get("episode_ids", []),
            "v2_gating_stats": ex_res.get("v2_gating_stats", {}),
        }
    finally:
        if not keep_mp4:
            _cleanup_mp4(mp4)


def harvest_and_extract_hs_game(
    game: dict[str, Any],
    *,
    cfg: FlywheelConfig,
    db: FlywheelDB,
    vlm_verifier: OpenCodeTeacherClient,
    keep_mp4: bool = False,
) -> dict[str, Any]:
    """Download one Hearthstone sub-game endgame slice, run OB mask + v2 extract + win/loss verify."""
    page = int(game["page"])
    gnum = int(game["game_num"])
    t_start = int(game["t_start"])
    t_end = int(game["t_end"])

    # Capture up to 420s ending at t_end + 14s (so hero shatter + WINNER broadcast graphic are inside!)
    slice_s = max(max(0, t_start - 10), t_end - 420)
    slice_e = t_end + 14
    clip_range = f"{format_seconds_hms(slice_s)}-{format_seconds_hms(slice_e)}"
    range_slug = clip_range.replace(":", "")
    source_prefix = f"walkthrough:card:hearthstone:{HS_BVID}_p{page:02d}_{range_slug}"

    with db.connect() as conn:
        existing = conn.execute(
            "SELECT episode_id, event_count, meta_json FROM episodes WHERE source_ref LIKE ? LIMIT 1",
            (f"{source_prefix}%",),
        ).fetchone()
    if existing is not None:
        ex_meta = json.loads(existing["meta_json"] or "{}")
        return {
            "skipped_existing": True,
            "page": page,
            "game_num": gnum,
            "episode_id": existing["episode_id"],
            "events": int(existing["event_count"]),
            "outcome": ex_meta.get("outcome"),
        }

    h_res = harvest_bilibili_video(
        url_or_bvid=HS_BVID,
        genre="card",
        game_id="hearthstone",
        cfg=cfg,
        pages=[page],
        clip_range=clip_range,
        view_mode="tournament_ob",
        mask_profile="hearthstone_tournament_ob",
        max_height=720,
    )
    mp4 = Path(h_res["clips"][0]["video_file"])
    try:
        ex_res = extract_walkthrough_video(
            video_path=mp4,
            genre="card",
            game_id="hearthstone",
            cfg=cfg,
            db=db,
            enable_v2=True,
            view_mode="tournament_ob",
            mask_profile="hearthstone_tournament_ob",
            sample_fps=5.0,
        )
        outcome = str(ex_res.get("outcome") or "truncated")
        verify_note = "scene_gate_hero_shatter"
        # If hero shatter did not trigger (e.g. concede / fast broadcast cut to WINNER cam), verify tail frames!
        if outcome not in ("win", "loss") and ex_res.get("episode_ids"):
            v_out, v_note = _verify_hs_end_outcome_via_vlm(
                mp4,
                work_dir=cfg.data_root,
                teacher=vlm_verifier,
            )
            outcome = v_out
            verify_note = v_note

        is_win = outcome == "win"
        for ep_id in ex_res.get("episode_ids", []):
            ep = db.get_episode(ep_id)
            if ep:
                meta = json.loads(ep.get("meta_json") or "{}")
                meta["outcome"] = outcome
                meta["won"] = is_win
                meta["objectiveScore"] = 1.0 if is_win else 0.0
                meta["milestoneAdvanced"] = is_win
                meta["hs_page"] = page
                meta["hs_game_num"] = gnum
                meta["hs_part_title"] = str(game.get("part_title") or "")
                meta["hs_outcome_verifier"] = verify_note
                db.update_episode_meta(episode_id=ep_id, meta=meta)
                ep_meta_path = Path(ep["raw_dir"]) / "meta.json"
                if ep_meta_path.is_file():
                    ep_meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return {
            "skipped_existing": False,
            "page": page,
            "game_num": gnum,
            "clip_range": clip_range,
            "episodes_created": ex_res.get("episodes_created", 0),
            "events_created": ex_res.get("events_created", 0),
            "outcome": outcome,
            "verify_note": verify_note,
            "episode_ids": ex_res.get("episode_ids", []),
            "v2_gating_stats": ex_res.get("v2_gating_stats", {}),
        }
    finally:
        if not keep_mp4:
            _cleanup_mp4(mp4)


def pre_filter_ak_skill_clicks(db: FlywheelDB, *, max_clicks_per_ep: int = 2) -> int:
    """Pre-reject excess low-diff `arknights_skill_click` candidates to avoid wasting Teacher calls.

    Keeps 100% of `arknights_deploy_drag` & `arknights_direction_drag` events and up to
    `max_clicks_per_ep` highest-diff `arknights_skill_click` events per episode.
    """
    trimmed = 0
    for ep in db.list_episodes(limit=100000):
        if ep.get("game_id") != "arknights":
            continue
        evs = db.get_episode_events(ep["episode_id"])
        unann_clicks = []
        kept_already = 0
        for ev in evs:
            tags = json.loads(ev.get("tags_json") or "[]")
            if "arknights_skill_click" not in tags:
                continue
            if ev.get("annotated_at"):
                if "teacher_unreasonable" not in tags:
                    kept_already += 1
            elif ev.get("verify_status") == "pending":
                unann_clicks.append(ev)
        allow = max(0, int(max_clicks_per_ep) - kept_already)
        if len(unann_clicks) <= allow:
            continue
        unann_clicks.sort(key=lambda e: float(e.get("screen_diff") or 0.0), reverse=True)
        for drop_ev in unann_clicks[allow:]:
            db.update_event_annotation(
                event_id=int(drop_ev["id"]),
                thought_text="自动预筛：超额技能点击候选，保留配对拖拽样本。",
                confidence=0.0,
                tags=[*json.loads(drop_ev.get("tags_json") or "[]"), "teacher_unreasonable", "pre_filtered_skill_click_cap"],
                annotated_at=utc_now_iso(),
            )
            db.update_event_verification(
                event_id=int(drop_ev["id"]),
                verify_status="reject",
                reasons=["pre_filtered_skill_click_cap"],
            )
            trimmed += 1
    return trimmed


def pre_filter_hs_end_turn_clicks(db: FlywheelDB, *, max_end_turn_per_ep: int = 2) -> int:
    """Pre-reject excess `end_turn_click` candidates in Hearthstone before Teacher calls."""
    trimmed = 0
    for ep in db.list_episodes(limit=100000):
        if ep.get("game_id") != "hearthstone":
            continue
        evs = db.get_episode_events(ep["episode_id"])
        unann_et = []
        kept_already = 0
        for ev in evs:
            tags = json.loads(ev.get("tags_json") or "[]")
            if "end_turn_click" not in tags:
                continue
            if ev.get("annotated_at"):
                if "teacher_unreasonable" not in tags:
                    kept_already += 1
            elif ev.get("verify_status") == "pending":
                unann_et.append(ev)
        allow = max(0, int(max_end_turn_per_ep) - kept_already)
        if len(unann_et) <= allow:
            continue
        unann_et.sort(key=lambda e: float(e.get("screen_diff") or 0.0), reverse=True)
        for drop_ev in unann_et[allow:]:
            db.update_event_annotation(
                event_id=int(drop_ev["id"]),
                thought_text="自动预筛：超额结束回合点击候选，控制回合结束点击占比。",
                confidence=0.0,
                tags=[*json.loads(drop_ev.get("tags_json") or "[]"), "teacher_unreasonable", "pre_filtered_end_turn_cap"],
                annotated_at=utc_now_iso(),
            )
            db.update_event_verification(
                event_id=int(drop_ev["id"]),
                verify_status="reject",
                reasons=["pre_filtered_end_turn_cap"],
            )
            trimmed += 1
    return trimmed


def count_db_progress(db: FlywheelDB) -> dict[str, Any]:
    """Summarize episode outcomes and verified pass/pending counts per game."""
    eps = db.list_episodes(limit=100000)
    summary: dict[str, Any] = {
        "arknights": {
            "win_eps": 0,
            "non_win_eps": 0,
            "win_events_total": 0,
            "win_pass": 0,
            "win_drag_pass": 0,
            "win_click_pass": 0,
            "win_pending": 0,
            "strata_pass": {},
            "strata_drag_pass": {},
        },
        "hearthstone": {
            "win_eps": 0,
            "loss_eps": 0,
            "truncated_eps": 0,
            "win_events_total": 0,
            "win_pass": 0,
            "win_pending": 0,
            "win_drag_pass": 0,
            "win_click_pass": 0,
            "win_end_turn_pass": 0,
        },
    }
    for ep in eps:
        gid = str(ep["game_id"])
        if gid not in summary:
            continue
        meta = json.loads(ep.get("meta_json") or "{}")
        out = str(meta.get("outcome") or "truncated").lower()
        evs = db.get_episode_events(ep["episode_id"])
        if gid == "arknights":
            if out == "win":
                summary["arknights"]["win_eps"] += 1
                summary["arknights"]["win_events_total"] += len(evs)
                st = str(meta.get("ak_chapter_stratum") or "unknown")
                for ev in evs:
                    if ev["verify_status"] == "pass":
                        summary["arknights"]["win_pass"] += 1
                        summary["arknights"]["strata_pass"][st] = summary["arknights"]["strata_pass"].get(st, 0) + 1
                        dsl = str(ev.get("action_dsl") or "")
                        if dsl.startswith("ACT drag="):
                            summary["arknights"]["win_drag_pass"] += 1
                            summary["arknights"]["strata_drag_pass"][st] = summary["arknights"]["strata_drag_pass"].get(st, 0) + 1
                        else:
                            summary["arknights"]["win_click_pass"] += 1
                    elif ev["verify_status"] == "pending":
                        summary["arknights"]["win_pending"] += 1
            else:
                summary["arknights"]["non_win_eps"] += 1
        else:
            if out == "win":
                summary["hearthstone"]["win_eps"] += 1
                summary["hearthstone"]["win_events_total"] += len(evs)
                for ev in evs:
                    if ev["verify_status"] == "pass":
                        summary["hearthstone"]["win_pass"] += 1
                        dsl = str(ev.get("action_dsl") or "")
                        tags = json.loads(ev.get("tags_json") or "[]")
                        if dsl.startswith("ACT drag="):
                            summary["hearthstone"]["win_drag_pass"] += 1
                        else:
                            summary["hearthstone"]["win_click_pass"] += 1
                            if "end_turn_click" in tags:
                                summary["hearthstone"]["win_end_turn_pass"] += 1
                    elif ev["verify_status"] == "pending":
                        summary["hearthstone"]["win_pending"] += 1
            elif out == "loss":
                summary["hearthstone"]["loss_eps"] += 1
            else:
                summary["hearthstone"]["truncated_eps"] += 1
    return summary


def _finalize_episode_quality(db: FlywheelDB, episode_id: str) -> dict[str, Any]:
    """Run deterministic + teacher quality gate on all annotated events of an episode."""
    episode = db.get_episode(episode_id)
    if episode is None:
        return {"episode_id": episode_id, "pass": 0, "reject": 0}
    evs = db.get_episode_events(episode_id)
    if not evs:
        return {"episode_id": episode_id, "pass": 0, "reject": 0}
    annotated_evs = [ev for ev in evs if ev.get("annotated_at") or ev.get("step_mode") == "instant"]
    if not annotated_evs:
        return {"episode_id": episode_id, "pass": 0, "reject": 0}
    decisions = evaluate_episode_quality(episode=episode, events=annotated_evs, dino_url=None)
    pass_cnt = warn_cnt = reject_cnt = 0
    for dec in decisions:
        db.update_event_verification(event_id=dec.event_id, verify_status=dec.status, reasons=dec.reasons)
        if dec.status == "pass":
            pass_cnt += 1
        elif dec.status == "warn":
            warn_cnt += 1
        else:
            reject_cnt += 1
    still_pending = any(ev.get("verify_status") == "pending" for ev in db.get_episode_events(episode_id))
    if not still_pending:
        total = max(1, len(decisions))
        q = round(pass_cnt / float(total), 4)
        ep_status = "rejected" if (pass_cnt + warn_cnt == 0) else ("annotated" if (warn_cnt / float(total) > 0.30) else "verified")
        think_cnt = sum(1 for ev in evs if ev.get("step_mode") == "think")
        db.update_episode_status(episode_id=episode_id, status=ep_status, think_count=think_cnt, quality_score=q)
    return {"episode_id": episode_id, "pass": pass_cnt, "warn": warn_cnt, "reject": reject_cnt}


def annotate_pending_batches_concurrent(
    *,
    cfg: FlywheelConfig,
    db: FlywheelDB,
    game_id: str,
    include_outcomes: tuple[str, ...] = ("win",),
    max_loss_episodes: int = 0,
    batch_size: int = 5,
    workers: int = 6,
    allowed_ak_strata: set[str] | None = None,
    ak_stratum_drag_targets: dict[str, int] | None = None,
    hs_target_drag_pass: int | None = None,
    hs_target_post_quota: int | None = None,
) -> dict[str, Any]:
    """True batch-level concurrent OpenCode annotation eliminating single-episode tail stragglers.

    Every chunk of `batch_size` events is an independent parallel work item committed immediately
    to SQLite WAL, with episode quality gates updated as chunks finish and prompt early-stop once
    exact drag/stratum/post-quota targets are reached.
    """
    eps = db.list_episodes(limit=100000)
    work_items: list[tuple[str, dict[str, Any], list[dict[str, Any]]]] = []
    touched_eps: set[str] = set()
    loss_added = 0
    bsz = max(1, int(batch_size))

    for ep in eps:
        if str(ep["game_id"]) != game_id:
            continue
        meta = json.loads(ep.get("meta_json") or "{}")
        out = str(meta.get("outcome") or "").lower()
        if out in include_outcomes:
            if game_id == "arknights" and allowed_ak_strata is not None:
                st = str(meta.get("ak_chapter_stratum") or "")
                if st not in allowed_ak_strata:
                    continue
        elif out == "loss" and loss_added < max_loss_episodes:
            loss_added += 1
        else:
            continue

        evs = db.get_episode_events(ep["episode_id"])
        if not evs:
            continue
        modes = classify_episode_steps(evs, force_think_interval=12)
        for ev, mode in zip(evs, modes):
            if ev.get("step_mode") != mode:
                db.update_event_annotation(event_id=int(ev["id"]), step_mode=mode)
                ev["step_mode"] = mode

        pending_evs = [
            ev
            for ev in evs
            if ev["step_mode"] == "think"
            and ev.get("verify_status") == "pending"
            and not (ev.get("thought_text") and ev.get("annotated_at"))
        ]
        if not pending_evs:
            # Finalize quality gate if annotated events remain unverified
            if any(ev.get("verify_status") == "pending" for ev in evs):
                _finalize_episode_quality(db, ep["episode_id"])
            continue
        touched_eps.add(ep["episode_id"])
        for off in range(0, len(pending_evs), bsz):
            work_items.append((ep["episode_id"], ep, pending_evs[off : off + bsz]))

    if not work_items:
        return {"batches_total": 0, "batches_done": 0, "touched_episodes": 0}

    # Interleave work items across episodes so different episodes advance in lockstep
    by_ep_chunks: dict[str, list[tuple[str, dict[str, Any], list[dict[str, Any]]]]] = {}
    for wi in work_items:
        by_ep_chunks.setdefault(wi[0], []).append(wi)
    interleaved: list[tuple[str, dict[str, Any], list[dict[str, Any]]]] = []
    ep_keys = list(by_ep_chunks.keys())
    max_len = max(len(v) for v in by_ep_chunks.values())
    for c_idx in range(max_len):
        for ek in ep_keys:
            if c_idx < len(by_ep_chunks[ek]):
                interleaved.append(by_ep_chunks[ek][c_idx])

    slot_cycle = OPENCODE_WORKERS_MODELS[: max(1, min(int(workers), len(OPENCODE_WORKERS_MODELS)))]
    _log(
        f"Starting batch-level concurrent OpenCode annotation: game={game_id}, "
        f"batches={len(interleaved)} (episodes={len(touched_eps)}, workers={len(slot_cycle)}, batch_size={bsz})"
    )

    stop_evt = threading.Event()
    lock = threading.Lock()
    batches_done = 0
    remaining_per_ep = {ek: len(v) for ek, v in by_ep_chunks.items()}

    def _check_stop_locked() -> None:
        prog = count_db_progress(db)
        if game_id == "arknights" and ak_stratum_drag_targets:
            sd = prog["arknights"]["strata_drag_pass"]
            if all(sd.get(st, 0) >= tgt for st, tgt in ak_stratum_drag_targets.items()):
                _log(f"  [target-reached] arknights strata_drag_pass={sd} >= {ak_stratum_drag_targets}")
                stop_evt.set()
        elif game_id == "hearthstone" and (hs_target_drag_pass or hs_target_post_quota):
            hs_p = prog["hearthstone"]
            drag_n = hs_p["win_drag_pass"]
            est_pq = min(hs_p["win_pass"], int(drag_n / 0.75)) if drag_n > 0 else 0
            if (not hs_target_drag_pass or drag_n >= hs_target_drag_pass) and (
                not hs_target_post_quota or est_pq >= hs_target_post_quota
            ):
                _log(
                    f"  [target-reached] hearthstone win_pass={hs_p['win_pass']} drag_pass={drag_n} "
                    f"est_post_quota={est_pq}"
                )
                stop_evt.set()

    def _run_batch(b_idx: int, item: tuple[str, dict[str, Any], list[dict[str, Any]]]) -> dict[str, Any]:
        nonlocal batches_done
        ep_id, ep, chunk = item
        if stop_evt.is_set():
            return {"episode_id": ep_id, "skipped": True}
        meta = json.loads(ep.get("meta_json") or "{}")
        if game_id == "arknights" and ak_stratum_drag_targets:
            st = str(meta.get("ak_chapter_stratum") or "")
            tgt = ak_stratum_drag_targets.get(st)
            if tgt is not None:
                with lock:
                    cur_d = count_db_progress(db)["arknights"]["strata_drag_pass"].get(st, 0)
                if cur_d >= tgt:
                    return {"episode_id": ep_id, "skipped_stratum": st}

        primary_m, fallbacks = slot_cycle[b_idx % len(slot_cycle)]
        teacher = OpenCodeTeacherClient(
            model_name=primary_m,
            fallback_models=fallbacks,
            timeout_seconds=180.0,
            temp_root=cfg.data_root / "_oc_tmp",
        )
        raw_dir = Path(ep["raw_dir"])
        goal = str(meta.get("goal") or "")
        hint = str(meta.get("system_prompt_hint") or "")
        content: list[dict[str, Any]] = []
        valid_chunk: list[tuple[dict[str, Any], list[str]]] = []
        img_cursor = 1
        lines = [
            "你是一名专业的多模态游戏数据集标注专家。下面给出同一局游戏连续多个候选操作事件，每个事件按顺序附带 2~3 张图（执行前、[可选中间浮层]、执行后）。",
            f"游戏: {ep['game_id']} (品类: {ep['genre']}) | 操作提示: {hint or '通用游戏交互'} | 目标: {goal or '推进对局获胜'}",
            "",
        ]
        for ev in chunk:
            fb_p = raw_dir / str(ev["frame_before"])
            fa_p = raw_dir / str(ev["frame_after"])
            fm_rel = ev.get("frame_mid")
            fm_p = (raw_dir / str(fm_rel)) if fm_rel and (raw_dir / str(fm_rel)).is_file() else None
            if not fb_p.is_file() or not fa_p.is_file():
                continue
            try:
                tags = json.loads(ev.get("tags_json") or "[]")
            except json.JSONDecodeError:
                tags = []
            valid_chunk.append((ev, tags))
            if fm_p is not None:
                img_desc = f"图{img_cursor}=执行前 / 图{img_cursor+1}=中间浮层 / 图{img_cursor+2}=执行后"
                img_cursor += 3
                content.append({"type": "image_url", "image_url": {"url": encode_image_data_url(fb_p)}})
                content.append({"type": "image_url", "image_url": {"url": encode_image_data_url(fm_p)}})
                content.append({"type": "image_url", "image_url": {"url": encode_image_data_url(fa_p)}})
            else:
                img_desc = f"图{img_cursor}=执行前 / 图{img_cursor+1}=执行后"
                img_cursor += 2
                content.append({"type": "image_url", "image_url": {"url": encode_image_data_url(fb_p)}})
                content.append({"type": "image_url", "image_url": {"url": encode_image_data_url(fa_p)}})
            lines.append(
                f"- seq={ev['seq']} ({img_desc}): 候选动作=`{ev['action_dsl']}`, diff={float(ev.get('screen_diff') or 0.0):.3f}, tags={tags}"
            )

        if not valid_chunk:
            return {"episode_id": ep_id, "annotated": 0}

        lines.extend(
            [
                "",
                "规则要求：",
                "1. 每个事件以执行前当下第一人称视角写 thought（2~3句，<=180字），严禁剧透（禁用「结果看到/第二张图/第三张图/之后显示」等后见之明措辞）。",
                "2. 若画面仅为纯自动战斗、抽牌/法术结算动画、对手回合、备战界面或通关横幅而无玩家真实输入，必须设 action_reasonable=false！",
                "3. 若为真实玩家操作，请结合执行前/中间浮层/执行后三帧精确校准归一化 [0..1000] 坐标，在 refined_action_dsl 输出标准单行 `ACT drag=x1,y1->x2,y2` 或 `ACT click=x,y`（无需修改则填 null）。",
                "4. expected_outcome（<=40字）写简洁动作意图与预期效果，不要复读 thought；observed_outcome（<=50字）写实际观察变化。",
                f'只输出一个合法 JSON 对象: {{"items": [{{"seq": ..., "thought": "...", "expected_outcome": "...", "observed_outcome": "...", "action_reasonable": true, "confidence": 0.9, "tags": ["..."], "refined_action_dsl": null}}]}}（共 {len(valid_chunk)} 项，seq 必须与上方一一对应）。',
            ]
        )
        content.insert(0, {"type": "text", "text": "\n".join(lines)})

        t0 = time.time()
        batch_parsed: dict[int, HindsightResult] = {}
        try:
            raw_reply = teacher.complete(messages=[{"role": "user", "content": content}], max_tokens=1600, temperature=0.2)
            batch_parsed = _parse_batched_hindsight_items(raw_reply)
        except Exception:  # noqa: BLE001
            batch_parsed = {}

        ann_ok = 0
        for ev, tags in valid_chunk:
            seq = int(ev["seq"])
            parsed = batch_parsed.get(seq)
            if parsed is None:
                fb_p = raw_dir / str(ev["frame_before"])
                fa_p = raw_dir / str(ev["frame_after"])
                fm_rel = ev.get("frame_mid")
                fm_p = (raw_dir / str(fm_rel)) if fm_rel and (raw_dir / str(fm_rel)).is_file() else None
                single_msgs = build_hindsight_messages(
                    genre=str(ep["genre"]),
                    game_id=str(ep["game_id"]),
                    goal=goal,
                    system_hint=hint,
                    action_dsl=str(ev["action_dsl"]),
                    screen_diff=float(ev.get("screen_diff", 0.0)),
                    tags=tags,
                    frame_before_path=fb_p,
                    frame_after_path=fa_p,
                    frame_mid_path=fm_p,
                    ocr_text=ev.get("ocr_text"),
                    prior_thoughts=[],
                )
                try:
                    single_raw = teacher.complete(messages=single_msgs, temperature=0.2)
                    parsed = parse_hindsight_response(single_raw)
                except Exception:  # noqa: BLE001
                    parsed = HindsightResult(
                        thought="教师输出格式异常，跳过该步反思。",
                        expected_outcome="",
                        observed_outcome="",
                        action_reasonable=False,
                        confidence=0.0,
                        tags=["teacher_parse_error"],
                        refined_action_dsl=None,
                    )
            merged_tags = list(dict.fromkeys([*tags, *parsed.tags]))
            db.update_event_annotation(
                event_id=int(ev["id"]),
                thought_text=parsed.thought,
                expected_outcome=parsed.expected_outcome,
                observed_outcome=parsed.observed_outcome,
                tags=merged_tags,
                confidence=parsed.confidence,
                teacher_model=teacher.model_name,
                action_dsl=parsed.refined_action_dsl,
                annotated_at=utc_now_iso(),
            )
            ann_ok += 1

        dt = time.time() - t0
        with lock:
            batches_done += 1
            remaining_per_ep[ep_id] = max(0, remaining_per_ep.get(ep_id, 1) - 1)
            q_res = _finalize_episode_quality(db, ep_id)
            _log(
                f"  [batch {batches_done:3d}/{len(interleaved)} {primary_m.split('/')[-1]}] "
                f"{ep_id[:42]} +{ann_ok}evs (ep_pass={q_res['pass']} ep_rej={q_res['reject']}, {dt:.1f}s)"
            )
            if batches_done % 3 == 0 or remaining_per_ep[ep_id] == 0:
                _check_stop_locked()
        return {"episode_id": ep_id, "annotated": ann_ok}

    with ThreadPoolExecutor(max_workers=len(slot_cycle)) as pool:
        futs = [pool.submit(_run_batch, idx, wi) for idx, wi in enumerate(interleaved)]
        for fut in as_completed(futs):
            try:
                fut.result()
            except Exception as exc:  # noqa: BLE001
                _log(f"  [batch-error] {type(exc).__name__}: {exc}")

    # Finalize all touched episodes cleanly
    for ep_id in touched_eps:
        _finalize_episode_quality(db, ep_id)
    return {"batches_total": len(interleaved), "batches_done": batches_done, "touched_episodes": len(touched_eps)}


def annotate_pending_episodes_concurrent(
    *,
    cfg: FlywheelConfig,
    db: FlywheelDB,
    game_id: str | None = None,
    include_outcomes: tuple[str, ...] = ("win",),
    max_loss_episodes: int = 2,
    batch_size: int = 4,
    workers: int = 3,
    target_pass_by_game: dict[str, int] | None = None,
    ak_stratum_caps: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Run multi-model batched `opencode-gemini` hindsight annotation with SQLite checkpointing.

    For Arknights, interleaves episodes weighted across all 4 chapter strata (`ch0_2`, `ch3_5`,
    `ch6_7`, `ch8_plus`) so early stopping never starves late chapters (Ch6–Ch11).
    """
    eps = db.list_episodes(limit=100000)
    queue: list[str] = []
    ak_by_stratum: dict[str, list[str]] = {k: [] for k in AK_STRATA_RATIOS}
    loss_added = 0
    for ep in eps:
        gid = str(ep["game_id"])
        if game_id and gid != game_id:
            continue
        meta = json.loads(ep.get("meta_json") or "{}")
        out = str(meta.get("outcome") or "").lower()
        evs = db.get_episode_events(ep["episode_id"])
        has_pending = any(ev.get("verify_status") == "pending" for ev in evs)
        if not has_pending:
            continue
        if out in include_outcomes:
            if gid == "arknights":
                st = str(meta.get("ak_chapter_stratum") or "ch3_5")
                ak_by_stratum.setdefault(st, []).append(ep["episode_id"])
            else:
                queue.append(ep["episode_id"])
        elif out == "loss" and loss_added < max_loss_episodes:
            queue.append(ep["episode_id"])
            loss_added += 1

    # Weighted round-robin interleaving across Arknights chapter strata (2:4:3:2 ~= 20:35:25:20)
    if any(ak_by_stratum.values()):
        weight_pattern = ["ch3_5", "ch6_7", "ch8_plus", "ch0_2", "ch3_5", "ch6_7", "ch3_5", "ch8_plus", "ch0_2", "ch3_5", "ch6_7"]
        s_cur = {k: 0 for k in ak_by_stratum}
        while True:
            prog_any = False
            for st in weight_pattern:
                lst = ak_by_stratum.get(st, [])
                if s_cur.get(st, 0) < len(lst):
                    queue.append(lst[s_cur[st]])
                    s_cur[st] += 1
                    prog_any = True
            if not prog_any:
                break

    if not queue:
        return {"annotated_episodes": 0, "results": []}

    _log(f"Starting concurrent batched OpenCode annotation: {len(queue)} episodes (workers={workers}, batch_size={batch_size})")
    stop_evt = threading.Event()
    results: list[dict[str, Any]] = []
    lock = threading.Lock()
    slot_cycle = OPENCODE_WORKERS_MODELS[: max(1, min(int(workers), len(OPENCODE_WORKERS_MODELS)))]

    def _run_one(idx: int, ep_id: str) -> dict[str, Any]:
        if stop_evt.is_set():
            return {"episode_id": ep_id, "skipped_target_reached": True}
        if ak_stratum_caps:
            ep_row = db.get_episode(ep_id)
            if ep_row and ep_row.get("game_id") == "arknights":
                ep_st = str(json.loads(ep_row.get("meta_json") or "{}").get("ak_chapter_stratum") or "")
                cap_st = ak_stratum_caps.get(ep_st)
                if cap_st is not None:
                    with lock:
                        cur_st = count_db_progress(db)["arknights"]["strata_pass"].get(ep_st, 0)
                    if cur_st >= cap_st:
                        return {"episode_id": ep_id, "skipped_stratum_cap": ep_st}
        primary_m, fallbacks = slot_cycle[idx % len(slot_cycle)]
        teacher = OpenCodeTeacherClient(
            model_name=primary_m,
            fallback_models=fallbacks,
            timeout_seconds=180.0,
            temp_root=cfg.data_root / "_oc_tmp",
        )
        t0 = time.time()
        res = annotate_episode_batched(
            episode_id=ep_id,
            db=db,
            cfg=cfg,
            teacher=teacher,
            batch_size=batch_size,
            stop_event=stop_evt,
        )
        dt = time.time() - t0
        _log(
            f"  [ann:{primary_m.split('/')[-1]}] {ep_id}: status={res['status']} "
            f"pass={res['pass']} reject={res['reject']} ({dt:.1f}s)"
        )
        if target_pass_by_game:
            with lock:
                prog = count_db_progress(db)
                if game_id and game_id in target_pass_by_game:
                    cur = prog[game_id]["win_pass"]
                    if cur >= target_pass_by_game[game_id]:
                        # For Arknights, only early-stop when ALL 4 chapter strata have meaningful coverage!
                        if game_id == "arknights" and ak_stratum_caps:
                            st_pass = prog["arknights"]["strata_pass"]
                            if all(st_pass.get(k, 0) >= int(v * 0.70) for k, v in ak_stratum_caps.items()):
                                _log(f"  [target-reached] arknights balanced win_pass={cur} strata={st_pass}")
                                stop_evt.set()
                        else:
                            _log(f"  [target-reached] {game_id} win_pass={cur} >= {target_pass_by_game[game_id]}")
                            stop_evt.set()
        return res

    with ThreadPoolExecutor(max_workers=len(slot_cycle)) as pool:
        futs = [pool.submit(_run_one, idx, ep_id) for idx, ep_id in enumerate(queue)]
        for fut in as_completed(futs):
            try:
                results.append(fut.result())
            except Exception as exc:  # noqa: BLE001
                _log(f"  [ann-error] {type(exc).__name__}: {exc}")
                results.append({"error": str(exc)})
    return {"annotated_episodes": len(results), "results": results}


def backfill_ocr_idle_aware(
    *,
    cfg: FlywheelConfig,
    db: FlywheelDB,
    ocr_url: str = "http://127.0.0.1:18082",
    max_wait_idle_sec: int = 300,
    pace_sec: float = 0.04,
) -> dict[str, Any]:
    """Idle-aware, concurrency=1 RapidOCR `:18082` backfill over verified winning events."""
    profiles = load_whitelist_profiles(cfg.config_dir)
    # 1. Check RapidOCR service health first (non-invasive GET /health)
    healthy = False
    try:
        with httpx.Client(timeout=3.0) as client:
            r = client.get(f"{ocr_url.rstrip('/')}/health")
            healthy = r.status_code == 200
    except Exception:  # noqa: BLE001
        healthy = False
    if not healthy:
        _log(f"[ocr-backfill] RapidOCR {ocr_url} unavailable; skipping backfill cleanly.")
        return {"ok": False, "reason": "ocr_service_unavailable", "updated": 0, "skipped": 0}

    # 2. Wait calmly for local GPU idle so we never add jitter to active M6 live runs
    waited = 0
    while waited < max_wait_idle_sec:
        idle, reason = check_local_gpu_idle(profiles, max_gpu_util=25.0)
        if idle:
            break
        _log(f"[ocr-backfill] Waiting for local idle ({reason}), waited={waited}s/{max_wait_idle_sec}s...")
        time.sleep(15)
        waited += 15

    # Collect verified `pass` events from `win` episodes lacking ocr_text
    targets: list[tuple[int, Path]] = []
    for ep in db.list_episodes(limit=100000):
        meta = json.loads(ep.get("meta_json") or "{}")
        if str(meta.get("outcome") or "").lower() != "win":
            continue
        raw_dir = Path(ep["raw_dir"])
        for ev in db.get_episode_events(ep["episode_id"]):
            if ev.get("verify_status") != "pass":
                continue
            if ev.get("ocr_text") and str(ev["ocr_text"]).strip():
                continue
            img_p = raw_dir / str(ev["frame_before"])
            if img_p.is_file():
                targets.append((int(ev["id"]), img_p))

    _log(f"[ocr-backfill] Backfilling {len(targets)} verified win frames at concurrency=1 via {ocr_url}...")
    updated = 0
    errors = 0
    t0 = time.time()
    with httpx.Client(timeout=15.0) as client:
        for idx, (ev_id, img_p) in enumerate(targets, 1):
            # Re-check GPU idle periodically (every 100 images) to yield if a live run resumes
            if idx % 100 == 0:
                idle, reason = check_local_gpu_idle(profiles, max_gpu_util=40.0)
                if not idle:
                    _log(f"[ocr-backfill] Pausing 15s for busy local GPU ({reason})...")
                    time.sleep(15)
            try:
                b64 = base64.b64encode(img_p.read_bytes()).decode("ascii")
                resp = client.post(
                    f"{ocr_url.rstrip('/')}/ocr",
                    json={"imageDataUrl": f"data:image/jpeg;base64,{b64}"},
                )
                if resp.status_code == 200:
                    data = resp.json()
                    lines = [
                        str(ln.get("text") or "").strip()
                        for ln in (data.get("lines") or [])
                        if isinstance(ln, dict) and str(ln.get("text") or "").strip() and float(ln.get("score") or 0.0) >= 0.55
                    ]
                    ocr_str = "\n".join(lines)[:600]
                    if ocr_str:
                        db.update_event_annotation(event_id=ev_id, ocr_text=ocr_str)
                        updated += 1
                else:
                    errors += 1
            except Exception:  # noqa: BLE001
                errors += 1
            if pace_sec > 0:
                time.sleep(pace_sec)
            if idx % 200 == 0 or idx == len(targets):
                _log(f"[ocr-backfill] Progress {idx}/{len(targets)} updated={updated} errors={errors} ({time.time()-t0:.1f}s)")

    return {
        "ok": True,
        "targets": len(targets),
        "updated": updated,
        "errors": errors,
        "elapsed_sec": round(time.time() - t0, 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Channel 3b v2 V4.5 (v3.2) Stratified Batch Pipeline")
    parser.add_argument("--data-root", default=str(DEFAULT_BATCH_ROOT))
    parser.add_argument("--ak-target-min", type=int, default=490)
    parser.add_argument("--ak-target-max", type=int, default=550)
    parser.add_argument("--hs-target-min", type=int, default=490)
    parser.add_argument("--hs-target-max", type=int, default=550)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--hs-harvest-workers", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--skip-ak-primary", action="store_true")
    parser.add_argument("--skip-ak-topup", action="store_true")
    parser.add_argument("--skip-ocr", action="store_true")
    parser.add_argument("--ocr-url", default="http://127.0.0.1:18082")
    args = parser.parse_args()

    batch_root = Path(args.data_root)
    cfg = FlywheelConfig(data_root=batch_root)
    cfg.ensure_dirs()
    db = FlywheelDB(cfg.db_path)

    _log(f"=== Channel 3b v2 V4.5 Batch Start | root={batch_root} ===")

    vlm_verifier = OpenCodeTeacherClient(
        model_name="google-ai-plan/gemini-4-neon",
        fallback_models=("google-ai-plan/gemini-4-carbon", "google-ai-plan/gemini-4-hydrogen"),
        timeout_seconds=120.0,
        temp_root=cfg.data_root / "_oc_tmp",
    )

    # ------------------------------------------------------------------
    # PHASE 1: Stratified Arknights Harvest & Extract (BV1St4y1M7JT)
    # ------------------------------------------------------------------
    _log("[Phase 1] Fetching Arknights BV1St4y1M7JT page list...")
    _, ak_pages = fetch_bilibili_video_metadata(AK_BVID)
    ak_primary, ak_reserve = build_stratified_ak_plan(ak_pages, primary_total=36, reserve_total=72)
    _log(
        f"[Phase 1] Arknights plan: primary={len(ak_primary)} stages, reserve={len(ak_reserve)} stages | "
        f"primary strata={ {s: sum(1 for x in ak_primary if x['stratum']==s) for s in AK_STRATA_RATIOS} }"
    )
    _write_live_status(batch_root, "phase1_ak_harvest", db, {"ak_primary": len(ak_primary)})

    ak_harvest_log: list[dict[str, Any]] = []
    zero_cache_path = batch_root / "_ak_zero_event_pages.json"
    zero_pages: set[int] = set(json.loads(zero_cache_path.read_text(encoding="utf-8"))) if zero_cache_path.is_file() else set()
    if not args.skip_ak_primary:
        for idx, item in enumerate(ak_primary, 1):
            if int(item["page"]) in zero_pages:
                continue
            try:
                r = harvest_and_extract_arknights_item(item, cfg=cfg, db=db, vlm_verifier=vlm_verifier)
                ak_harvest_log.append(r)
                if not r.get("skipped_existing"):
                    if int(r.get("events_created") or 0) == 0:
                        zero_pages.add(int(item["page"]))
                        zero_cache_path.write_text(json.dumps(sorted(zero_pages)), encoding="utf-8")
                    _log(
                        f"  [AK {idx:2d}/{len(ak_primary)}] p={item['page']} ({item['part_title']}, {item['stratum']}): "
                        f"events={r.get('events_created')} outcome={r.get('outcome')} ({r.get('verify_note', '')})"
                    )
                if idx % 4 == 0 or idx == len(ak_primary):
                    _write_live_status(batch_root, "phase1_ak_harvest", db, {"ak_done": idx, "ak_total": len(ak_primary)})
            except Exception as exc:  # noqa: BLE001
                _log(f"  [AK ERR] p={item['page']} ({item['part_title']}): {exc}")

    # Clean any partial video files left from interrupted downloads
    for leftover in cfg.inbox_videos_dir.rglob("*.part"):
        _cleanup_mp4(leftover)
    for leftover in cfg.inbox_videos_dir.rglob("*.mp4"):
        _cleanup_mp4(leftover)

    if not args.skip_ak_topup:
        # Target >=85% drag across all 4 Arknights chapters so post-quota export hits 500~550 cleanly!
        ak_target_drags_total = int(round(args.ak_target_max * 0.87))
        ak_stratum_drag_targets = {
            st: max(45, int(round(ak_target_drags_total * r)))
            for st, r in AK_STRATA_RATIOS.items()
        }

        prog = count_db_progress(db)
        ak_need_clicks = 0 if prog["arknights"]["win_click_pass"] >= int(args.ak_target_max * 0.16) else 2
        trimmed_clicks = pre_filter_ak_skill_clicks(db, max_clicks_per_ep=ak_need_clicks)
        _log(f"[Phase 1b] Pre-filtered {trimmed_clicks} excess noisy arknights_skill_click candidates (max_clicks_per_ep={ak_need_clicks}).")

        # Annotate only Arknights strata that still have a drag deficit (skips surplus ch6_7 / ch8_plus stragglers!)
        deficit_strata = {
            st for st, tgt in ak_stratum_drag_targets.items()
            if prog["arknights"]["strata_drag_pass"].get(st, 0) < tgt
        }
        if deficit_strata:
            _log(
                f"[Phase 1b] Running batch-level OpenCode annotation on deficit Arknights strata={sorted(deficit_strata)} "
                f"(drag_targets={ak_stratum_drag_targets}, current={prog['arknights']['strata_drag_pass']})..."
            )
            _write_live_status(batch_root, "phase1b_ak_annotate", db)
            annotate_pending_batches_concurrent(
                cfg=cfg,
                db=db,
                game_id="arknights",
                include_outcomes=("win",),
                max_loss_episodes=0,
                batch_size=args.batch_size,
                workers=args.workers,
                allowed_ak_strata=deficit_strata,
                ak_stratum_drag_targets=ak_stratum_drag_targets,
            )

        # Dynamic stratum-targeted top-up for Arknights (pulls ONLY from deficit chapters until drag targets met!)
        prog = count_db_progress(db)
        _log(f"[Phase 1c] Arknights post-wave1 progress: {prog['arknights']}")
        _write_live_status(batch_root, "phase1c_ak_topup", db)
        reserve_by_stratum: dict[str, list[dict[str, Any]]] = {k: [] for k in AK_STRATA_RATIOS}
        for it in ak_reserve:
            reserve_by_stratum.setdefault(it["stratum"], []).append(it)

        while True:
            st_drag = prog["arknights"]["strata_drag_pass"]
            missing_strata = [
                s for s in AK_STRATA_RATIOS.keys()
                if st_drag.get(s, 0) < ak_stratum_drag_targets[s] and reserve_by_stratum.get(s)
            ]
            if not missing_strata:
                break
            # Sort by largest relative deficit first
            missing_strata.sort(key=lambda s: st_drag.get(s, 0) / float(max(1, ak_stratum_drag_targets[s])))
            batch_extra: list[dict[str, Any]] = []
            while len(batch_extra) < 8:
                added_round = False
                for s in missing_strata:
                    if len(batch_extra) < 8 and reserve_by_stratum.get(s):
                        batch_extra.append(reserve_by_stratum[s].pop(0))
                        added_round = True
                if not added_round:
                    break
            if not batch_extra:
                break
            for item in batch_extra:
                try:
                    r = harvest_and_extract_arknights_item(item, cfg=cfg, db=db, vlm_verifier=vlm_verifier)
                    ak_harvest_log.append(r)
                    _log(
                        f"  [AK TOPUP] p={item['page']} ({item['part_title']}, {item['stratum']}): "
                        f"events={r.get('events_created')} outcome={r.get('outcome')}"
                    )
                except Exception as exc:  # noqa: BLE001
                    _log(f"  [AK TOPUP ERR] p={item['page']}: {exc}")
            ak_need_clicks = 0 if prog["arknights"]["win_click_pass"] >= int(args.ak_target_max * 0.16) else 1
            pre_filter_ak_skill_clicks(db, max_clicks_per_ep=ak_need_clicks)
            annotate_pending_batches_concurrent(
                cfg=cfg,
                db=db,
                game_id="arknights",
                include_outcomes=("win",),
                max_loss_episodes=0,
                batch_size=args.batch_size,
                workers=args.workers,
                allowed_ak_strata=set(missing_strata),
                ak_stratum_drag_targets=ak_stratum_drag_targets,
            )
            prog = count_db_progress(db)
            _log(f"[Phase 1c] Arknights after topup: {prog['arknights']}")
            _write_live_status(batch_root, "phase1c_ak_topup", db)
    else:
        _log(f"[Phase 1] Skipping Arknights top-up (--skip-ak-topup). Current DB: {count_db_progress(db)['arknights']}")

    # ------------------------------------------------------------------
    # PHASE 2: Hearthstone Tournament OB Winning Games (BV1bdxt6fEyW)
    # ------------------------------------------------------------------
    hs_catalog_path = batch_root / "_hs_scan" / "hs_games_catalog.json"
    if not hs_catalog_path.is_file():
        raise FileNotFoundError(f"Missing Hearthstone game catalog: {hs_catalog_path}")
    hs_catalog = json.loads(hs_catalog_path.read_text(encoding="utf-8"))
    substantive_hs = [g for g in hs_catalog if int(g.get("dur", 0)) >= 180]
    by_page: dict[int, list[dict[str, Any]]] = {}
    for g in substantive_hs:
        by_page.setdefault(int(g["page"]), []).append(g)
    hs_ordered: list[dict[str, Any]] = []
    page_order = [1, 2, 4, 5, 6, 7, 8, 9, 10, 3]
    cursors = {p: 0 for p in page_order}
    while True:
        added_any = False
        for p in page_order:
            lst = by_page.get(p, [])
            if cursors[p] < len(lst):
                hs_ordered.append(lst[cursors[p]])
                cursors[p] += 1
                added_any = True
        if not added_any:
            break

    _log(f"[Phase 2] Hearthstone substantive sub-games pool: {len(hs_ordered)} games across {len(by_page)} matches")
    _write_live_status(batch_root, "phase2_hs_harvest", db, {"hs_pool": len(hs_ordered)})

    hs_cursor = 0
    wave_num = 0
    while True:
        prog = count_db_progress(db)
        # Estimate post-quota Hearthstone yield (drag_pass / 0.75 cap)
        hs_drag = prog["hearthstone"]["win_drag_pass"]
        hs_est_post_quota = min(prog["hearthstone"]["win_pass"], int(hs_drag / 0.75)) if hs_drag > 0 else 0
        _log(
            f"[Phase 2] HS progress: win_eps={prog['hearthstone']['win_eps']} loss_eps={prog['hearthstone']['loss_eps']} "
            f"win_pass={prog['hearthstone']['win_pass']} drag_pass={hs_drag} est_post_quota={hs_est_post_quota}"
        )
        if hs_est_post_quota >= args.hs_target_min:
            _log(f"[Phase 2] Hearthstone target reached ({hs_est_post_quota} >= {args.hs_target_min})!")
            break
        if hs_cursor >= len(hs_ordered):
            _log("[Phase 2] Exhausted all substantive Hearthstone sub-games in catalog.")
            break

        wave_num += 1
        # Harvest in parallel (3 workers) until we add target_new_wins games per wave
        target_new_wins = 12 if wave_num == 1 else 6
        new_wins_this_wave = 0
        hs_w = max(1, min(int(args.hs_harvest_workers), 4))
        hs_slots = OPENCODE_WORKERS_MODELS[:hs_w]

        while new_wins_this_wave < target_new_wins and hs_cursor < len(hs_ordered):
            chunk_n = min(max(hs_w * 2, (target_new_wins - new_wins_this_wave) * 2), len(hs_ordered) - hs_cursor)
            wave_slice = [(hs_cursor + i + 1, hs_ordered[hs_cursor + i]) for i in range(chunk_n)]
            hs_cursor += chunk_n

            def _harvest_one(slot_i: int, seq_no: int, g_item: dict[str, Any]) -> tuple[int, dict[str, Any], dict[str, Any]]:
                pm, fb = hs_slots[slot_i % len(hs_slots)]
                tv = OpenCodeTeacherClient(
                    model_name=pm,
                    fallback_models=fb,
                    timeout_seconds=120.0,
                    temp_root=cfg.data_root / "_oc_tmp",
                )
                return seq_no, g_item, harvest_and_extract_hs_game(g_item, cfg=cfg, db=db, vlm_verifier=tv)

            with ThreadPoolExecutor(max_workers=hs_w) as hpool:
                hfuts = [hpool.submit(_harvest_one, i, seq_no, g_item) for i, (seq_no, g_item) in enumerate(wave_slice)]
                for fut in as_completed(hfuts):
                    try:
                        seq_no, g_item, r = fut.result()
                        out = r.get("outcome")
                        if out == "win" and not r.get("skipped_existing"):
                            new_wins_this_wave += 1
                        _log(
                            f"  [HS {seq_no:2d}/{len(hs_ordered)}] p={g_item['page']} G{g_item['game_num']} ({g_item['dur']}s): "
                            f"outcome={out} events={r.get('events_created', r.get('events'))} note={r.get('verify_note', 'existing')}"
                        )
                    except Exception as exc:  # noqa: BLE001
                        _log(f"  [HS ERR] {type(exc).__name__}: {exc}")
            if new_wins_this_wave >= target_new_wins:
                break

        trimmed_et = pre_filter_hs_end_turn_clicks(db, max_end_turn_per_ep=2)
        if trimmed_et:
            _log(f"  [Phase 2] Pre-filtered {trimmed_et} excess Hearthstone end_turn_click candidates before Teacher.")
        annotate_pending_batches_concurrent(
            cfg=cfg,
            db=db,
            game_id="hearthstone",
            include_outcomes=("win",),
            max_loss_episodes=2 if wave_num == 1 else 0,
            batch_size=args.batch_size,
            workers=args.workers,
            hs_target_drag_pass=int(round(args.hs_target_max * 0.76)),
            hs_target_post_quota=int(args.hs_target_max),
        )
        _write_live_status(batch_root, "phase2_hs_wave_done", db, {"wave": wave_num, "hs_cursor": hs_cursor})

    # ------------------------------------------------------------------
    # PHASE 3: Idle-Aware Concurrency=1 RapidOCR `:18082` Backfill
    # ------------------------------------------------------------------
    _write_live_status(batch_root, "phase3_ocr_backfill", db)
    ocr_report: dict[str, Any] = {"skipped": True}
    if not args.skip_ocr:
        ocr_report = backfill_ocr_idle_aware(
            cfg=cfg,
            db=db,
            ocr_url=args.ocr_url,
            max_wait_idle_sec=300,
            pace_sec=0.02,
        )
        _log(f"[Phase 3] OCR Backfill done: {json.dumps(ocr_report, ensure_ascii=False)}")

    # ------------------------------------------------------------------
    # PHASE 4: Final Pure-Atomic v3.2 Pixel Export + 100% M2-6 Audit
    # ------------------------------------------------------------------
    export_dir = batch_root / "exports_v32_gated"
    _log(f"[Phase 4] Exporting final Pure-Atomic v3.2 pixel package -> {export_dir}")
    manifest = export_walkthrough_db_to_atomic_v32(
        db_path=cfg.db_path,
        out_dir=export_dir,
        outcome_gate=True,
        require_spectator_mask_for_ob=True,
        coord_space="pixel",
        max_end_turn_per_episode=2,
        max_end_turn_ratio_per_game={"hearthstone": 0.12},
        min_drag_ratio_per_game={"hearthstone": 0.75, "arknights": 0.85},
        max_samples_per_game={"arknights": args.ak_target_max, "hearthstone": args.hs_target_max},
        val_ratio=0.10,
        seed=42,
    )

    # Run 100% M2-6 & I2 purity audit over both train & val JSONLs
    audit_total = 0
    audit_pass = 0
    i2_pure_pass = 0
    ak_strata_exported: dict[str, int] = {}
    ep_meta_cache = {
        ep["episode_id"]: json.loads(ep.get("meta_json") or "{}")
        for ep in db.list_episodes(limit=100000)
    }
    for split_key in ("train_jsonl", "val_jsonl"):
        p = Path(manifest[split_key])
        if not p.is_file():
            continue
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            audit_total += 1
            chk = audit_atomic_sample_m2_6(row)
            if chk.get("ok"):
                audit_pass += 1
            sys_low = str(row["messages"][0]["content"]).lower()
            if all(k not in sys_low for k in ("decisionaudit", "hearthstone", "arknights", "炉石", "明日方舟")):
                i2_pure_pass += 1
            meta = row.get("sash_meta") or {}
            if meta.get("game_id") == "arknights":
                rid = str(meta.get("run_id") or "")
                st = str(ep_meta_cache.get(rid, {}).get("ak_chapter_stratum") or "unknown")
                ak_strata_exported[st] = ak_strata_exported.get(st, 0) + 1

    final_db_prog = count_db_progress(db)
    report = {
        "generated_at": utc_now_iso(),
        "batch_root": str(batch_root),
        "export_manifest": manifest,
        "db_progress": final_db_prog,
        "arknights_exported_chapter_strata": ak_strata_exported,
        "ocr_backfill": ocr_report,
        "m2_6_audit": {
            "total": audit_total,
            "passed": audit_pass,
            "pass_rate": round(audit_pass / float(max(1, audit_total)), 4),
            "i2_pure_passed": i2_pure_pass,
        },
    }
    report_path = batch_root / "batch_verification_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_live_status(batch_root, "completed", db, {"report_path": str(report_path)})
    _log(f"=== BATCH COMPLETE | report={report_path} ===")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
