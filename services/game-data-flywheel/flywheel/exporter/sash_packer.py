"""SASH-aligned Stage 1 (Instant) & Stage 2 (Two-Timescale) ms-swift dataset packer."""

from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
from pathlib import Path
from typing import Any

from flywheel.config import FlywheelConfig
from flywheel.db import FlywheelDB, utc_now_iso

DEFAULT_GENRE_QUOTAS: dict[str, float] = {
    "pokemon": 0.25,
    "card": 0.20,
    "avg": 0.20,
    "rpg": 0.15,
}

BASE_SYSTEM_PROMPT = (
    "你是通用多模态游戏智能体。每一步观察游戏画面并结合历史思考与当前目标，直接输出单行标准 ASCII 动作指令：\n"
    "- 按键/长按/组合键: ACT key=KEY | ACT hold=KEY MS | ACT keys=K1,K2 MS\n"
    "- 鼠标(坐标归一化0..1000): ACT click=X,Y | ACT rclick=X,Y | ACT drag=X1,Y1->X2,Y2 | ACT wheel=N\n"
    "- 等待/记录: ACT wait=MS | ACT note=\"文本\"\n"
    "仅在局面发生变化、需要规划或纠正偏差时先输出 <think>简短思考</think> 再输出 ACT；否则直接输出 ACT。"
)

STALL_RECOVERY_PROMPT_PREFIX = (
    "【连续停滞告警】最近连续多步画面几乎无变化，主角可能被墙壁/柜台/花丛/NPC 阻挡或被对话框挡住，"
    "请先输出 <think>简短思考</think> 诊断面前阻挡物与目标相对方向，再切换与刚才不同的有效 ACT 动作，严禁继续盲目复读！"
)


def _should_keep_stage1_think(ep_id: str, seq: Any, ratio: float) -> bool:
    if ratio <= 0.0:
        return False
    if ratio >= 1.0:
        return True
    bucket = int(hashlib.sha256(f"{ep_id}:{seq}".encode("utf-8")).hexdigest()[:8], 16) % 1000
    return bucket < round(ratio * 1000.0)


def _synthesize_stall_think(prev_act: str, cur_act: str, streak: int) -> str:
    return (
        f"连续 {streak} 步执行 `{prev_act}` 后画面均无明显变化，说明当前方向受阻或存在对话框/菜单遮挡，"
        f"必须停止重复无效输入，改用 `{cur_act}` 纠偏或交互脱困。"
    )


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _episode_split(episode_id: str, val_ratio: float) -> str:
    bucket = int(hashlib.sha256(episode_id.encode("utf-8")).hexdigest()[:8], 16) % 1000
    return "val" if bucket < round(val_ratio * 1000.0) else "train"


def _build_system_prompt(meta: dict[str, Any], genre: str, game_id: str) -> str:
    hint = str(meta.get("system_prompt_hint") or "").strip()
    goal = str(meta.get("goal") or "").strip()
    parts = [BASE_SYSTEM_PROMPT, f"当前游戏: {game_id} (品类: {genre})"]
    if hint:
        parts.append(f"操作提示: {hint}")
    if goal:
        parts.append(f"当前目标: {goal}")
    return "\n".join(parts)


def _assistant_reply(ev: dict[str, Any], include_think: bool) -> str:
    act = str(ev["action_dsl"]).strip()
    if include_think and ev.get("step_mode") == "think" and ev.get("thought_text"):
        thought = str(ev["thought_text"]).strip()
        return f"<think>{thought}</think>\n{act}"
    return act


def _copy_frame(raw_dir: Path, frame_rel: str, out_dir: Path, episode_id: str) -> str | None:
    src = raw_dir / frame_rel
    if not src.is_file():
        return None
    rel_out = f"images/{episode_id}/{Path(frame_rel).name}"
    _link_or_copy(src, out_dir / rel_out)
    return rel_out


_RARE_DSL_PREFIXES = ("ACT wheel=", "ACT drag=", "ACT hover=", "ACT rclick=", "ACT hold=ESC ")


def _is_rare_sash_event(ev: dict[str, Any]) -> bool:
    dsl = str(ev.get("action_dsl") or "").strip()
    return dsl == "ACT key=ESC" or any(dsl.startswith(p) for p in _RARE_DSL_PREFIXES)


def _build_episode_samples(
    *,
    episode: dict[str, Any],
    events: list[dict[str, Any]],
    out_dir: Path,
    stage1_window: int = 8,
    upper_sash_max: int = 6,
    lower_sash_max: int = 12,
    enable_stall_recovery: bool = False,
    stall_diff_threshold: float = 0.004,
    stall_streak_trigger: int = 2,
    stage1_keep_think_ratio: float = 0.0,
    rare_op_only: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build Stage 1 (Instant) and Stage 2 (SASH Two-Timescale) ms-swift samples."""
    ep_id = str(episode["episode_id"])
    genre = str(episode["genre"])
    game_id = str(episode["game_id"])
    raw_dir = Path(episode["raw_dir"])
    meta = json.loads(episode.get("meta_json") or "{}")
    sys_prompt = _build_system_prompt(meta, genre, game_id)

    # Filter to verified non-rejected events while keeping chronological order.
    eligible = [
        ev
        for ev in events
        if ev.get("verify_status") == "pass"
        and ev.get("human_review_status") != "reject"
        and (not rare_op_only or _is_rare_sash_event(ev))
    ]
    if not eligible:
        return [], []

    # Copy images once and attach normalized relative path.
    prepared: list[tuple[dict[str, Any], str]] = []
    for ev in eligible:
        rel_img = _copy_frame(raw_dir, str(ev["frame_before"]), out_dir, ep_id)
        if rel_img is not None:
            prepared.append((ev, rel_img))
    if not prepared:
        return [], []

    # --- Stage 1: Short-window Instant Action chunks ---
    stage1: list[dict[str, Any]] = []
    for start in range(0, len(prepared), stage1_window):
        chunk = prepared[start : start + stage1_window]
        messages: list[dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
        images: list[str] = []
        kept_think = 0
        for ev, img_rel in chunk:
            keep_think = _should_keep_stage1_think(ep_id, ev.get("seq", start), stage1_keep_think_ratio)
            if keep_think and ev.get("step_mode") == "think" and ev.get("thought_text"):
                kept_think += 1
            messages.append({"role": "user", "content": "<image>请输出下一步动作。"})
            messages.append(
                {
                    "role": "assistant",
                    "content": _assistant_reply(ev, include_think=keep_think),
                    "loss": True,
                }
            )
            images.append(img_rel)
        stage1.append(
            {
                "messages": messages,
                "images": images,
                "sash_meta": {
                    "stage": "stage1_instant",
                    "episode_id": ep_id,
                    "genre": genre,
                    "game_id": game_id,
                    "source": episode["source"],
                    "turns": len(chunk),
                    "kept_think_turns": kept_think,
                },
            }
        )

    # --- Stage 2: SASH Two-Timescale (Upper Sash loss=False + Lower Sash loss=True) ---
    stage2: list[dict[str, Any]] = []
    upper_sash: list[tuple[dict[str, Any], str]] = []
    lower_buf: list[tuple[dict[str, Any], str]] = []

    def emit_sash_sample(
        upper: list[tuple[dict[str, Any], str]],
        lower: list[tuple[dict[str, Any], str]],
    ) -> None:
        if not lower:
            return
        messages: list[dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
        images: list[str] = []
        stall_recovery_turns = 0
        for u_ev, u_img in upper[-upper_sash_max:]:
            messages.append({"role": "user", "content": "<image>[历史关键局面] 请决策并输出动作。"})
            messages.append(
                {
                    "role": "assistant",
                    "content": _assistant_reply(u_ev, include_think=True),
                    "loss": False,
                }
            )
            images.append(u_img)
        for l_ev, l_img in lower:
            stall_prefix = str(l_ev.get("_stall_prompt_prefix") or "").strip()
            if stall_prefix:
                stall_recovery_turns += 1
                user_text = f"<image>{stall_prefix} 请结合当前局面与历史记忆输出动作。"
            else:
                user_text = "<image>请结合当前局面与历史记忆输出动作。"
            messages.append({"role": "user", "content": user_text})
            messages.append(
                {
                    "role": "assistant",
                    "content": _assistant_reply(l_ev, include_think=True),
                    "loss": True,
                }
            )
            images.append(l_img)
        stage2.append(
            {
                "messages": messages,
                "images": images,
                "sash_meta": {
                    "stage": "stage2_sash",
                    "episode_id": ep_id,
                    "genre": genre,
                    "game_id": game_id,
                    "source": episode["source"],
                    "upper_sash_turns": min(len(upper), upper_sash_max),
                    "lower_sash_turns": len(lower),
                    "stall_recovery_turns": stall_recovery_turns,
                },
            }
        )

    stall_streak = 0
    last_stalled_action = ""
    for ev, img_rel in prepared:
        cur_ev = ev
        cur_act = str(ev.get("action_dsl") or "").strip()
        cur_diff = float(ev.get("screen_diff") or 0.0)
        is_recovery = False

        if enable_stall_recovery and stall_streak >= stall_streak_trigger:
            if (last_stalled_action and cur_act != last_stalled_action) or cur_diff >= stall_diff_threshold:
                is_recovery = True
                cur_ev = dict(ev)
                cur_ev["_stall_prompt_prefix"] = STALL_RECOVERY_PROMPT_PREFIX
                if cur_ev.get("step_mode") != "think" or not str(cur_ev.get("thought_text") or "").strip():
                    cur_ev["step_mode"] = "think"
                    cur_ev["thought_text"] = _synthesize_stall_think(
                        last_stalled_action or cur_act,
                        cur_act,
                        stall_streak,
                    )

        lower_buf.append((cur_ev, img_rel))
        is_think = (
            cur_ev.get("step_mode") == "think" and bool(cur_ev.get("thought_text"))
        ) or is_recovery
        if is_think or len(lower_buf) >= lower_sash_max:
            emit_sash_sample(upper_sash, lower_buf)
            if is_think:
                upper_sash.append((cur_ev, img_rel))
            lower_buf = []

        if cur_diff < stall_diff_threshold:
            stall_streak += 1
            last_stalled_action = cur_act
        else:
            stall_streak = 0
            last_stalled_action = ""

    if lower_buf:
        emit_sash_sample(upper_sash, lower_buf)

    return stage1, stage2


def _balance_by_genre(
    samples: list[dict[str, Any]],
    *,
    quotas: dict[str, float] = DEFAULT_GENRE_QUOTAS,
    max_oversample: float = 3.0,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Balance training samples across present genres with capped oversampling."""
    if not samples:
        return []
    rng = random.Random(seed)
    by_genre: dict[str, list[dict[str, Any]]] = {}
    for s in samples:
        g = str(s["sash_meta"]["genre"])
        by_genre.setdefault(g, []).append(s)

    present = list(by_genre.keys())
    if len(present) <= 1:
        return samples

    total_target = len(samples)
    weight_sum = sum(quotas.get(g, 0.15) for g in present)
    balanced: list[dict[str, Any]] = []
    for g in sorted(present):
        pool = by_genre[g]
        target_share = quotas.get(g, 0.15) / max(1e-6, weight_sum)
        desired = max(1, round(total_target * target_share))
        max_allowed = max(1, int(len(pool) * max_oversample))
        count = min(desired, max_allowed)
        if count <= len(pool):
            chosen = rng.sample(pool, count)
        else:
            reps = count // len(pool)
            rem = count % len(pool)
            chosen = pool * reps + rng.sample(pool, rem)
        balanced.extend(chosen)

    rng.shuffle(balanced)
    return balanced


def _estimate_tokens(samples: list[dict[str, Any]], tokens_per_image: int = 200) -> int:
    total = 0
    for s in samples:
        total += len(s.get("images", [])) * tokens_per_image
        for msg in s.get("messages", []):
            total += max(8, len(str(msg.get("content", ""))) // 2)
    return total


def export_sash_dataset(
    *,
    db: FlywheelDB,
    cfg: FlywheelConfig,
    out_dir: Path,
    val_ratio: float = 0.10,
    balance_genres: bool = True,
    seed: int = 42,
    enable_stall_recovery: bool = False,
    stall_diff_threshold: float = 0.004,
    stall_streak_trigger: int = 2,
    stage1_keep_think_ratio: float = 0.0,
    rare_op_only: bool = False,
) -> dict[str, Any]:
    """Export Stage 1 and Stage 2 SASH-aligned ms-swift JSONLs + manifest.json."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    episodes = [
        ep
        for ep in db.list_episodes(limit=100_000)
        if ep.get("status") in ("verified", "annotated")
    ]
    if not episodes:
        manifest = {
            "exported_at": utc_now_iso(),
            "episodes": 0,
            "splits": {},
            "note": "No verified/annotated episodes available yet.",
        }
        (out_dir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return manifest

    ep_ids = sorted(ep["episode_id"] for ep in episodes)
    split_map = {eid: _episode_split(eid, val_ratio) for eid in ep_ids}
    if val_ratio > 0 and len(ep_ids) >= 2 and "val" not in split_map.values():
        split_map[ep_ids[-1]] = "val"
    if len(ep_ids) >= 2 and "train" not in split_map.values():
        split_map[ep_ids[0]] = "train"

    s1_train: list[dict[str, Any]] = []
    s1_val: list[dict[str, Any]] = []
    s2_train: list[dict[str, Any]] = []
    s2_val: list[dict[str, Any]] = []

    genre_ep_counts: dict[str, int] = {}
    source_ep_counts: dict[str, int] = {}

    for ep in episodes:
        eid = str(ep["episode_id"])
        events = db.get_episode_events(eid)
        st1, st2 = _build_episode_samples(
            episode=ep,
            events=events,
            out_dir=out_dir,
            enable_stall_recovery=enable_stall_recovery,
            stall_diff_threshold=stall_diff_threshold,
            stall_streak_trigger=stall_streak_trigger,
            stage1_keep_think_ratio=stage1_keep_think_ratio,
            rare_op_only=rare_op_only,
        )
        if not st1 and not st2:
            continue
        genre_ep_counts[ep["genre"]] = genre_ep_counts.get(ep["genre"], 0) + 1
        source_ep_counts[ep["source"]] = source_ep_counts.get(ep["source"], 0) + 1
        if split_map[eid] == "val":
            s1_val.extend(st1)
            s2_val.extend(st2)
        else:
            s1_train.extend(st1)
            s2_train.extend(st2)

    if balance_genres:
        s1_train = _balance_by_genre(s1_train, seed=seed)
        s2_train = _balance_by_genre(s2_train, seed=seed + 1)

    files_data = {
        "stage1_instant_train.jsonl": s1_train,
        "stage1_instant_val.jsonl": s1_val,
        "stage2_sash_train.jsonl": s2_train,
        "stage2_sash_val.jsonl": s2_val,
    }
    for fname, rows in files_data.items():
        (out_dir / fname).write_text(
            ("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n") if rows else "",
            encoding="utf-8",
        )

    def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
        by_genre: dict[str, int] = {}
        stall_recovery_turns = 0
        kept_think_turns = 0
        for r in rows:
            meta = r["sash_meta"]
            g = meta["genre"]
            by_genre[g] = by_genre.get(g, 0) + 1
            stall_recovery_turns += int(meta.get("stall_recovery_turns", 0))
            kept_think_turns += int(meta.get("kept_think_turns", 0))
        return {
            "samples": len(rows),
            "by_genre": by_genre,
            "est_tokens": _estimate_tokens(rows),
            "stall_recovery_turns": stall_recovery_turns,
            "kept_think_turns": kept_think_turns,
        }

    manifest = {
        "exported_at": utc_now_iso(),
        "out_dir": str(out_dir),
        "recipe": {
            "enable_stall_recovery": bool(enable_stall_recovery),
            "stall_diff_threshold": float(stall_diff_threshold),
            "stall_streak_trigger": int(stall_streak_trigger),
            "stage1_keep_think_ratio": float(stage1_keep_think_ratio),
            "rare_op_only": bool(rare_op_only),
        },
        "episode_splits": {
            "train": sum(1 for v in split_map.values() if v == "train"),
            "val": sum(1 for v in split_map.values() if v == "val"),
        },
        "episodes_by_genre": genre_ep_counts,
        "episodes_by_source": source_ep_counts,
        "colab_recipe_note": "Mix with ~20% general multimodal QA/OCR data during Colab ms-swift QLoRA training.",
        "files": {fname: summarize(rows) for fname, rows in files_data.items()},
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest
