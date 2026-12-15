"""Resumable idle-aware annotation job worker."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

from flywheel.annotator.hindsight import (
    HindsightResult,
    build_hindsight_messages,
    parse_hindsight_response,
    sanitize_hindsight_thought,
)
from flywheel.action_dsl import validate_action_dsl
from flywheel.annotator.idle_guard import check_local_gpu_idle
from flywheel.annotator.quality_gate import evaluate_episode_quality
from flywheel.annotator.segmenter import classify_episode_steps
from flywheel.annotator.teacher_client import TeacherClient, encode_image_data_url
from flywheel.config import FlywheelConfig, load_whitelist_profiles
from flywheel.db import FlywheelDB, utc_now_iso


def annotate_episode(
    *,
    episode_id: str,
    db: FlywheelDB,
    cfg: FlywheelConfig,
    teacher: TeacherClient,
    dino_url: str | None = None,
    force_think_interval: int = 12,
    stop_event: threading.Event | None = None,
    max_event_retries: int = 3,
) -> dict[str, Any]:
    """Annotate one episode end-to-end (segment -> hindsight -> quality gate)."""
    episode = db.get_episode(episode_id)
    if episode is None:
        raise ValueError(f"Episode not found: {episode_id}")
    events = db.get_episode_events(episode_id)
    if not events:
        db.update_episode_status(episode_id=episode_id, status="rejected", error_msg="no_events")
        return {"episode_id": episode_id, "status": "rejected", "events": 0, "think_annotated": 0}

    meta = json.loads(episode.get("meta_json") or "{}")
    goal = str(meta.get("goal") or "")
    hint = str(meta.get("system_prompt_hint") or "")
    raw_dir = Path(episode["raw_dir"])

    # Step 1: Segment into instant vs think steps.
    modes = classify_episode_steps(events, force_think_interval=force_think_interval)
    for ev, mode in zip(events, modes):
        if ev.get("step_mode") != mode:
            db.update_event_annotation(event_id=int(ev["id"]), step_mode=mode)
            ev["step_mode"] = mode

    # Step 2: Run hindsight synthesis on 'think' steps not yet annotated.
    prior_thoughts: list[str] = []
    think_count = 0
    newly_annotated = 0
    for ev in events:
        if stop_event and stop_event.is_set():
            break
        if ev["step_mode"] != "think":
            continue
        think_count += 1
        if ev.get("thought_text") and ev.get("annotated_at"):
            prior_thoughts.append(str(ev["thought_text"]))
            continue

        try:
            tags = json.loads(ev.get("tags_json") or "[]")
        except json.JSONDecodeError:
            tags = []

        fb_path = raw_dir / str(ev["frame_before"])
        fa_path = raw_dir / str(ev["frame_after"])
        fm_rel = ev.get("frame_mid")
        fm_path = (raw_dir / str(fm_rel)) if fm_rel else None
        if fm_path is not None and not fm_path.is_file():
            fm_path = None
        if not fb_path.is_file() or not fa_path.is_file():
            continue

        messages = build_hindsight_messages(
            genre=str(episode["genre"]),
            game_id=str(episode["game_id"]),
            goal=goal,
            system_hint=hint,
            action_dsl=str(ev["action_dsl"]),
            screen_diff=float(ev.get("screen_diff", 0.0)),
            tags=tags,
            frame_before_path=fb_path,
            frame_after_path=fa_path,
            frame_mid_path=fm_path,
            ocr_text=ev.get("ocr_text"),
            prior_thoughts=prior_thoughts,
        )
        parsed: HindsightResult | None = None
        attempts = max(1, int(max_event_retries))
        for attempt in range(attempts):
            call_messages = messages
            temperature = 0.2
            if attempt > 0:
                call_messages = list(messages) + [
                    {
                        "role": "user",
                        "content": (
                            '注意：刚才的输出 JSON 语法无效。请仅输出严格合法 JSON，'
                            '字符串内部不要出现未转义的英文双引号 "（改用中文引号「」）。'
                        ),
                    }
                ]
                temperature = 0.35
            try:
                raw_reply = teacher.complete(messages=call_messages, temperature=temperature)
                parsed = parse_hindsight_response(raw_reply)
                break
            except (ValueError, json.JSONDecodeError):
                continue

        if parsed is None:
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
        prior_thoughts.append(parsed.thought)
        newly_annotated += 1

    # Step 3: Reload events and run deterministic + teacher quality gate.
    refreshed_events = db.get_episode_events(episode_id)
    decisions = evaluate_episode_quality(
        episode=episode,
        events=refreshed_events,
        dino_url=dino_url,
    )
    pass_cnt = 0
    warn_cnt = 0
    reject_cnt = 0
    for dec in decisions:
        db.update_event_verification(
            event_id=dec.event_id,
            verify_status=dec.status,
            reasons=dec.reasons,
        )
        if dec.status == "pass":
            pass_cnt += 1
        elif dec.status == "warn":
            warn_cnt += 1
        else:
            reject_cnt += 1

    total = max(1, len(decisions))
    quality_score = round(pass_cnt / float(total), 4)
    if pass_cnt + warn_cnt == 0:
        ep_status = "rejected"
    elif warn_cnt / float(total) > 0.30:
        ep_status = "annotated"
    else:
        ep_status = "verified"

    db.update_episode_status(
        episode_id=episode_id,
        status=ep_status,
        think_count=think_count,
        quality_score=quality_score,
    )
    return {
        "episode_id": episode_id,
        "status": ep_status,
        "events": len(decisions),
        "think_steps": think_count,
        "think_newly_annotated": newly_annotated,
        "pass": pass_cnt,
        "warn": warn_cnt,
        "reject": reject_cnt,
        "quality_score": quality_score,
    }


def _parse_batched_hindsight_items(raw_text: str) -> dict[int, HindsightResult]:
    """Parse `{"items": [{seq, thought, ...}, ...]}` batched teacher response keyed by `seq`."""
    s = (raw_text or "").strip()
    start = s.find("{")
    end = s.rfind("}")
    if start == -1 or end <= start:
        raise ValueError(f"Batched hindsight response has no JSON object: {raw_text[:180]!r}")
    data = json.loads(s[start : end + 1])
    items = data.get("items") if isinstance(data, dict) else None
    if not isinstance(items, list) or not items:
        raise ValueError("Batched hindsight response missing non-empty 'items' list")
    parsed_map: dict[int, HindsightResult] = {}
    for it in items:
        if not isinstance(it, dict) or it.get("seq") is None:
            continue
        seq = int(it["seq"])
        raw_thought = str(it.get("thought") or "").strip()
        thought, spoiler_flagged = sanitize_hindsight_thought(raw_thought)
        if not thought:
            thought = "观察当前画面状态，执行下一步交互以推进目标。"
        expected = " ".join(str(it.get("expected_outcome") or "").split())[:100]
        observed = " ".join(str(it.get("observed_outcome") or "").split())[:120]
        reasonable = bool(it.get("action_reasonable", True))
        try:
            confidence = max(0.0, min(1.0, float(it.get("confidence", 0.7))))
        except (TypeError, ValueError):
            confidence = 0.5
        raw_tags = it.get("tags")
        tags = [str(t).strip() for t in raw_tags if str(t).strip()][:6] if isinstance(raw_tags, list) else []
        if spoiler_flagged and "spoiler_sanitized" not in tags:
            tags.append("spoiler_sanitized")
        if not reasonable and "teacher_unreasonable" not in tags:
            tags.append("teacher_unreasonable")
        refined = it.get("refined_action_dsl")
        valid_refined: str | None = None
        if isinstance(refined, str) and refined.strip():
            try:
                valid_refined = validate_action_dsl(refined.strip()).canonical
            except ValueError:
                valid_refined = None
        parsed_map[seq] = HindsightResult(
            thought=thought,
            expected_outcome=expected,
            observed_outcome=observed,
            action_reasonable=reasonable,
            confidence=confidence,
            tags=tags,
            refined_action_dsl=valid_refined,
            spoiler_flagged=spoiler_flagged,
        )
    return parsed_map


def annotate_episode_batched(
    *,
    episode_id: str,
    db: FlywheelDB,
    cfg: FlywheelConfig,
    teacher: TeacherClient,
    batch_size: int = 4,
    dino_url: str | None = None,
    force_think_interval: int = 12,
    stop_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Annotate an episode in multi-event multimodal batches (with automatic single-event fallback).

    Commits every completed batch to SQLite immediately for crash-safe resumption.
    """
    episode = db.get_episode(episode_id)
    if episode is None:
        raise ValueError(f"Episode not found: {episode_id}")
    events = db.get_episode_events(episode_id)
    if not events:
        db.update_episode_status(episode_id=episode_id, status="rejected", error_msg="no_events")
        return {"episode_id": episode_id, "status": "rejected", "events": 0, "think_annotated": 0}

    meta = json.loads(episode.get("meta_json") or "{}")
    goal = str(meta.get("goal") or "")
    hint = str(meta.get("system_prompt_hint") or "")
    raw_dir = Path(episode["raw_dir"])

    modes = classify_episode_steps(events, force_think_interval=force_think_interval)
    for ev, mode in zip(events, modes):
        if ev.get("step_mode") != mode:
            db.update_event_annotation(event_id=int(ev["id"]), step_mode=mode)
            ev["step_mode"] = mode

    pending_evs = [
        ev for ev in events
        if ev["step_mode"] == "think" and not (ev.get("thought_text") and ev.get("annotated_at"))
    ]
    bsz = max(1, int(batch_size))
    if bsz == 1 or len(pending_evs) <= 1:
        return annotate_episode(
            episode_id=episode_id,
            db=db,
            cfg=cfg,
            teacher=teacher,
            dino_url=dino_url,
            force_think_interval=force_think_interval,
            stop_event=stop_event,
        )

    prior_thoughts = [
        str(ev["thought_text"])
        for ev in events
        if ev["step_mode"] == "think" and ev.get("thought_text") and ev.get("annotated_at")
    ]
    newly_annotated = 0

    for offset in range(0, len(pending_evs), bsz):
        if stop_event and stop_event.is_set():
            break
        chunk = pending_evs[offset : offset + bsz]
        content: list[dict[str, Any]] = []
        valid_chunk: list[tuple[dict[str, Any], list[str]]] = []
        img_cursor = 1
        lines = [
            "你是一名专业的多模态游戏数据集标注专家。下面给出同一局游戏连续多个候选操作事件，每个事件按顺序附带 2~3 张图（执行前、[可选中间浮层]、执行后）。",
            f"游戏: {episode['game_id']} (品类: {episode['genre']}) | 操作提示: {hint or '通用游戏交互'} | 目标: {goal or '推进对局获胜'}",
        ]
        if prior_thoughts:
            lines.append("前序思考摘要: " + " ; ".join(prior_thoughts[-2:]))
        lines.append("")

        for ev in chunk:
            fb_p = raw_dir / str(ev["frame_before"])
            fa_p = raw_dir / str(ev["frame_after"])
            fm_rel = ev.get("frame_mid")
            fm_p = (raw_dir / str(fm_rel)) if fm_rel else None
            if fm_p is not None and not fm_p.is_file():
                fm_p = None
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
            continue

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

        batch_parsed: dict[int, HindsightResult] = {}
        try:
            raw_reply = teacher.complete(messages=[{"role": "user", "content": content}], max_tokens=1600, temperature=0.2)
            batch_parsed = _parse_batched_hindsight_items(raw_reply)
        except Exception:  # noqa: BLE001
            batch_parsed = {}

        for ev, tags in valid_chunk:
            seq = int(ev["seq"])
            parsed = batch_parsed.get(seq)
            if parsed is None:
                # Single-event fallback for any missing/unparsed item in this batch
                fb_p = raw_dir / str(ev["frame_before"])
                fa_p = raw_dir / str(ev["frame_after"])
                fm_rel = ev.get("frame_mid")
                fm_p = (raw_dir / str(fm_rel)) if fm_rel and (raw_dir / str(fm_rel)).is_file() else None
                single_msgs = build_hindsight_messages(
                    genre=str(episode["genre"]),
                    game_id=str(episode["game_id"]),
                    goal=goal,
                    system_hint=hint,
                    action_dsl=str(ev["action_dsl"]),
                    screen_diff=float(ev.get("screen_diff", 0.0)),
                    tags=tags,
                    frame_before_path=fb_p,
                    frame_after_path=fa_p,
                    frame_mid_path=fm_p,
                    ocr_text=ev.get("ocr_text"),
                    prior_thoughts=prior_thoughts,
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
            prior_thoughts.append(parsed.thought)
            newly_annotated += 1

    # Finalize quality gate & episode status using standard single-source logic
    return annotate_episode(
        episode_id=episode_id,
        db=db,
        cfg=cfg,
        teacher=teacher,
        dino_url=dino_url,
        force_think_interval=force_think_interval,
        stop_event=stop_event,
    )


def run_annotation_worker(
    *,
    cfg: FlywheelConfig,
    db: FlywheelDB,
    teacher: TeacherClient,
    once: bool = False,
    limit: int | None = None,
    poll_interval: float = 10.0,
    dino_url: str | None = None,
    ignore_idle_guard: bool = False,
    stop_event: threading.Event | None = None,
    max_consecutive_failures: int = 3,
) -> dict[str, Any]:
    """Continuously or once consume `annotate_episode` jobs respecting local GPU idle guard."""
    profiles = load_whitelist_profiles(cfg.config_dir)
    worker_id = f"annotator-{teacher.provider_name}"
    stop = stop_event or threading.Event()
    summary = {
        "jobs_processed": 0,
        "jobs_failed": 0,
        "events_passed": 0,
        "events_warned": 0,
        "events_rejected": 0,
        "skipped_busy": 0,
    }
    consecutive_failures = 0

    while not stop.is_set():
        if limit is not None and summary["jobs_processed"] >= limit:
            break

        if teacher.provider_name == "local-ninfer" and not ignore_idle_guard:
            idle, _reason = check_local_gpu_idle(profiles)
            if not idle:
                summary["skipped_busy"] += 1
                if once:
                    break
                stop.wait(poll_interval)
                continue

        job = db.claim_next_job("annotate_episode", worker_id=worker_id, lease_seconds=600)
        if job is None:
            if once:
                break
            stop.wait(poll_interval)
            continue

        job_id = int(job["job_id"])
        ep_id = str(job["ref_id"])
        try:
            res = annotate_episode(
                episode_id=ep_id,
                db=db,
                cfg=cfg,
                teacher=teacher,
                dino_url=dino_url,
                stop_event=stop,
            )
            db.complete_job(job_id)
            consecutive_failures = 0
            summary["jobs_processed"] += 1
            summary["events_passed"] += int(res.get("pass", 0))
            summary["events_warned"] += int(res.get("warn", 0))
            summary["events_rejected"] += int(res.get("reject", 0))
        except Exception as exc:  # noqa: BLE001
            db.fail_job(job_id, str(exc))
            summary["jobs_failed"] += 1
            consecutive_failures += 1
            if once and consecutive_failures >= max(1, int(max_consecutive_failures)):
                break

    return summary
