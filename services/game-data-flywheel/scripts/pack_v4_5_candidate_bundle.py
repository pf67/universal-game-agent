#!/usr/bin/env python3
"""Zero-trust V4.5 (v3.2) Pure-Atomic Candidate Bundle Assembler & Auditor.

Assembles:
  1. Cleaned & `v3.2`-upgraded V4.4 baseline SFT/DPO (100% stripped of `decision_audit`,
     `audit_*`/`lipservice_audit`/`hypothesis_id`/`verification_plan` DPO pairs, and
     historical 0-score/losing Hegemony runs).
  2. Signed-off M6 `v3.2` live trajectories:
     - `m6-2-pixel-t1-t5-v32` (5/5 completed, 2x weight)
     - `m6-3-hegemony-v32-gemini` (9:3 win, 3x weight, reversible UI fidget stripped)
     - `m6-4b-trials-of-innocence-courtroom` (explicit milestone whitelist, uiChanged=False
       stripped, 4x on `memory.search_narrative` tool_calls, 3x on courtroom deduction /
       evidence-present steps, 1x on remaining UI-changed steps)
  3. M6 Outcome-Progress DPO (`m6-3-hegemony-v32-local` loss + reversible fidget negatives
     paired against `m6-3-hegemony-v32-gemini` win + `m6-2` win).
  4. Channel 3b v2 Bilibili pixel batch (`exports_v32_gated`: Arknights + Hearthstone OB,
     `coord_space="pixel"`, `outcome_gate=True`, `spectator_masked=True`, `:18082` OCR).

ANTI-EARLY-TRIGGER GUARDRAIL:
  This script ONLY writes `atomic_v4_5_bundle.candidate.tar` + `atomic_v4_5_manifest.json`.
  It NEVER writes `atomic_v4_5_bundle.tar` or `atomic_v4_5_bundle.tar.sha256` (which is
  watched by the WSL G4 autopilot `--wait-for-bundle` valve).
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import random
import shutil
import sys
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

SERVICE_DIR = Path(__file__).resolve().parent.parent
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from flywheel.exporter.atomic_sft_packer import (  # noqa: E402
    ATOMIC_PIXEL_SYSTEM_PROMPT_V32,
    _build_raw_turn_user_prompt,
    _extract_raw_turn_samples,
    _extract_reply_op_name,
    _render_raw_elements_block,
    audit_atomic_sample_m2_6,
    build_outcome_progress_dpo_from_samples,
    convert_sample_to_v32,
    strip_legacy_audit_from_reply,
)

DEFAULT_DATA_ROOT = Path(r"G:\AI\airi\tmp\game-data-flywheel")
DEFAULT_V44_STAGING = DEFAULT_DATA_ROOT / "v4_4_atomic_staging"
DEFAULT_M6_ROOT = Path(r"G:\AI\airi\tmp\m6-validation")
DEFAULT_LHV1_DIR = Path(r"G:\AI\airi\tmp\long-horizon-validation\lhv-1-pokemon-leafgreen-300steps-v43")
DEFAULT_C3B_EXPORT = DEFAULT_DATA_ROOT / "channel3b_v2_v45_batch" / "exports_v32_gated"
DEFAULT_STAGING_DIR = DEFAULT_DATA_ROOT / "v4_5_atomic_staging"
DEFAULT_CANDIDATE_TAR = DEFAULT_DATA_ROOT / "atomic_v4_5_bundle.candidate.tar"
DEFAULT_MANIFEST_JSON = DEFAULT_DATA_ROOT / "atomic_v4_5_manifest.json"

# Historical Hegemony runs verified on disk to be `loss`, `draw`, or `max_steps` (0-score / non-win)
DROP_HISTORICAL_HEGEMONY_GROUPS = (
    "v43_a2:",
    "v42-endgame-hegemony",
    "v42-v1compat-hegemony",
    "v42-v2struct-hegemony",
    "m3_6:hegemony",
    "atomic-live-hegemony",
    "hegemony-bare-think",
    "teacher-gemini31pro-hegemony-v43-n3",
    "teacher-gemini31pro-hegemony-p1",
)

# Legacy audit DPO kinds to remove 100% in v3.2
AUDIT_DPO_KIND_TOKENS = (
    "audit",
    "lipservice",
    "forbidden_diag",
    "hypothesis_id",
    "verification_plan",
)

# Zero-tolerance residual tokens checked across ALL serialized SFT & DPO rows
RESIDUAL_AUDIT_TOKENS = (
    "decisionaudit",
    "decision_audit",
    "failedapproachsignatures",
    "acknowledgedhypothesisid",
    "verificationplan",
    "hypothesisid",
    "diagnosisid",
)

COURTROOM_EVIDENCE_KEYWORDS = (
    "出示",
    "举证",
    "指证",
    "呈堂",
    "证物",
    "矛盾",
    "威慑",
    "追问",
    "反驳",
    "指控",
    "辩驳",
    "质证",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(16 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size == src.stat().st_size:
        return
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _get_group_key(row: dict[str, Any]) -> str:
    for mk in ("sash_meta", "dpo_meta", "meta"):
        m = row.get(mk)
        if isinstance(m, dict) and m.get("group_key"):
            return str(m["group_key"])
    return ""


def _has_residual_audit(row: dict[str, Any]) -> bool:
    parts: list[str] = []
    for msg in row.get("messages") or []:
        parts.append(str(msg.get("content") or ""))
    if "rejected_response" in row:
        parts.append(str(row.get("rejected_response") or ""))
    joined = "\n".join(parts).lower()
    return any(tok in joined for tok in RESIDUAL_AUDIT_TOKENS)


def _copy_referenced_images(
    row: dict[str, Any],
    *,
    src_root: Path,
    dst_root: Path,
    rel_prefix: str = "",
) -> bool:
    """Ensure every image in `row['images']` exists under `dst_root`, optionally rewriting relative path."""
    imgs = list(row.get("images") or [])
    if not imgs:
        return True
    new_imgs: list[str] = []
    for raw_rel in imgs:
        rel_clean = str(raw_rel).replace("\\", "/").lstrip("/")
        src_p = src_root / rel_clean
        if not src_p.is_file() or src_p.stat().st_size <= 0:
            return False
        if rel_prefix and not rel_clean.startswith(rel_prefix):
            # Rewrite e.g. `images/walkthrough/...` -> `images/channel3b_v2/...`
            tail = rel_clean[len("images/") :] if rel_clean.startswith("images/") else rel_clean
            dst_rel = f"{rel_prefix.rstrip('/')}/{tail}"
        else:
            dst_rel = rel_clean
        _link_or_copy(src_p, dst_root / dst_rel)
        new_imgs.append(dst_rel)
    row["images"] = new_imgs
    return True


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        ("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n") if rows else "",
        encoding="utf-8",
    )


def _extract_reply_op_or_tool(reply_text: str) -> str:
    raw = str(reply_text or "").strip()
    if "</think>" in raw:
        raw = raw.split("</think>", 1)[1].strip()
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            if obj.get("mode") == "tool_call" and obj.get("capability"):
                return str(obj["capability"])
            if obj.get("mode") == "macro" and obj.get("macroId"):
                return "run_macro"
            act = obj.get("action")
            if isinstance(act, dict) and act.get("op"):
                return str(act["op"])
    except Exception:
        pass
    return _extract_reply_op_name(reply_text) or "unknown"


def _load_m64b_ui_unchanged_steps(m64b_dir: Path) -> set[int]:
    """Identify `stepIndex` values where `uiChanged == False` in M6-4B courtroom trace."""
    unchanged: set[int] = set()
    sft_p = m64b_dir / "match-01" / "sft_raw_turns.jsonl"
    if not sft_p.is_file():
        return unchanged
    for idx, ln in enumerate(sft_p.read_text(encoding="utf-8").splitlines(), 1):
        if not ln.strip():
            continue
        t = json.loads(ln)
        if t.get("uiChanged") is False:
            unchanged.add(int(t.get("stepIndex") or idx))
    return unchanged


def extract_lhv1_trainer_no_flee_vaccine(
    *,
    lhv1_dir: Path,
    staging_dir: Path,
    max_dpo_pairs: int = 24,
    max_sft_pivots: int = 16,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """Extract clean s1..s8 forest exploration + on-policy trainer-battle no-flee pivot vaccine.

    Strictly blocks raw `s16..s300` `►逃跑` `press_key("a")` loop turns from SFT positives,
    and constructs deduplicated `v3.2` DPO pairs (`v32_onpolicy_trainer_battle_no_flee_pivot`)
    + matching `left`/`up` pivot SFT positives from verified 4-grid `►逃跑` menu frames.
    """
    match_dir = lhv1_dir / "match-01"
    sft_p = match_dir / "sft_raw_turns.jsonl"
    if not sft_p.is_file():
        return [], [], {"missing": 1}

    rows = _load_jsonl(sft_p)
    stats: dict[str, int] = {
        "forest_s1_s8_sft": 0,
        "flee_menu_candidates": 0,
        "vaccine_dpo_pairs": 0,
        "vaccine_sft_pivots": 0,
        "vaccine_sft_left": 0,
        "vaccine_sft_up": 0,
    }
    sft_out: list[dict[str, Any]] = []
    dpo_out: list[dict[str, Any]] = []

    # 1) Clean s1..s8 overworld/battle-entry turns only (NEVER s9..s300 raw flee loop!)
    for turn in rows:
        si = int(turn.get("stepIndex") or 0)
        if not (1 <= si <= 8):
            continue
        if turn.get("uiChanged") is False:
            continue
        img_src = Path(str(turn.get("beforeScreenshotPath") or ""))
        if not img_src.is_file():
            img_src = match_dir / "screens" / img_src.name
        if not img_src.is_file() or img_src.stat().st_size <= 0:
            continue
        atts = turn.get("llmAttempts") or []
        if not atts:
            continue
        att = atts[-1]
        raw_reply = strip_legacy_audit_from_reply(str(att.get("rawOutput") or "").strip())
        if not raw_reply:
            continue
        obs_b = turn.get("observationBefore") or {}
        rendered_elems, _, _ = _render_raw_elements_block(obs_b)
        expect_think = bool(att.get("enableThinking"))
        u_text = _build_raw_turn_user_prompt(
            turn=turn,
            is_pixel=True,
            enable_thinking=expect_think,
            rendered_elems=rendered_elems,
            include_dual_frame=False,
            prompt_mode="v3.2",
        )
        rel_img = f"images/atomic/lhv1_leafgreen_vaccine/{img_src.name}"
        _link_or_copy(img_src, staging_dir / rel_img)
        sample = convert_sample_to_v32(
            {
                "messages": [
                    {"role": "system", "content": ATOMIC_PIXEL_SYSTEM_PROMPT_V32},
                    {"role": "user", "content": u_text},
                    {"role": "assistant", "content": raw_reply},
                ],
                "images": [rel_img],
                "sash_meta": {
                    "stage": "atomic_v4",
                    "category": "tier2_pixel" if expect_think else "tier1_pixel",
                    "source": "lhv1_leafgreen_forest_s1_s8",
                    "v4_5_source": "lhv1_leafgreen_vaccine",
                    "surface": "pixel",
                    "tier": "tier2_escalated" if expect_think else "tier1_direct",
                    "prompt_format_version": "v3.2",
                    "diagnostic_policy": "advisory_progress",
                    "game_id": str(turn.get("gameId") or "pokemon_leafgreen"),
                    "step_index": si,
                    "group_key": "lhv1:pokemon_leafgreen_forest_s1_s8",
                },
            }
        )
        if not _has_residual_audit(sample) and audit_atomic_sample_m2_6(sample).get("ok"):
            sft_out.append(sample)
            stats["forest_s1_s8_sft"] += 1

    # 2) Verify 4-grid ►逃跑 menu frames via bottom-region pixel match against frame-0601.png (or frame-0040.png)
    ref_p = match_dir / "screens" / "frame-0601.png"
    if not ref_p.is_file():
        ref_p = match_dir / "screens" / "frame-0040.png"
    if not ref_p.is_file():
        return sft_out, dpo_out, stats

    ref_bot = np.asarray(Image.open(ref_p).convert("RGB").resize((160, 120)), dtype=np.float32)[78:, :, :]
    menu_turns: list[tuple[int, dict[str, Any], Path, str]] = []
    for turn in rows:
        si = int(turn.get("stepIndex") or 0)
        if not (20 <= si <= 280):
            continue
        na = turn.get("normalizedAction") or {}
        if str(na.get("op") or "") != "press_key" or str(na.get("key") or "").lower() != "a":
            continue
        atts = turn.get("llmAttempts") or []
        if not atts:
            continue
        att = atts[-1]
        # Prefer genuine Tier-2 on-policy frames (`enableThinking=True`) where V4.3 actually reasoned & still pressed 'a'
        if not bool(att.get("enableThinking")):
            continue
        wm = str(turn.get("workingMemoryDigest") or "")
        if not any(kw in wm for kw in ("不能逃跑", "无法使用逃跑", "无法逃跑", "训练家")):
            continue
        img_src = Path(str(turn.get("beforeScreenshotPath") or ""))
        if not img_src.is_file():
            img_src = match_dir / "screens" / img_src.name
        if not img_src.is_file() or img_src.stat().st_size <= 0:
            continue
        arr_bot = np.asarray(Image.open(img_src).convert("RGB").resize((160, 120)), dtype=np.float32)[78:, :, :]
        diff_bot = float(np.mean(np.abs(arr_bot - ref_bot)) / 255.0)
        if diff_bot >= 0.03:
            continue
        rej_raw = strip_legacy_audit_from_reply(str(att.get("rawOutput") or "").strip())
        if not rej_raw or '"key":"a"' not in rej_raw.replace(" ", "").lower():
            continue
        menu_turns.append((si, turn, img_src, rej_raw))

    stats["flee_menu_candidates"] = len(menu_turns)
    if not menu_turns:
        return sft_out, dpo_out, stats

    # Evenly sample up to `max_dpo_pairs` distinct frames across s20..s280
    pick_n = min(int(max_dpo_pairs), len(menu_turns))
    if pick_n == len(menu_turns):
        picked = menu_turns
    else:
        idxs = sorted({int(round(i * (len(menu_turns) - 1) / float(max(1, pick_n - 1)))) for i in range(pick_n)})
        picked = [menu_turns[i] for i in idxs]

    left_chosen_variants = [
        (
            "<think>\n"
            "1) Visual/Diff: 画面处于四格战斗主菜单，我方残血红条且光标停在右下角「►逃跑」。\n"
            "2) Check: 记忆与前序系统反馈已确认训练家对战禁止逃跑，继续按 a 只会原地循环。\n"
            "3) Decision: 按 left 将光标移至左下角「宝可梦」项，准备切换健康队友继续对战。\n"
            "</think>\n"
            '{"mode":"act","action":{"op":"press_key","key":"left","repeat":1},"goalStatus":"in_progress",'
            '"rationale":"训练家对战禁止逃跑，按左键移至宝可梦项准备换人。",'
            '"memoryNotes":[{"key":"trainer_no_flee","scope":"strategy","fact":"训练家对战不能逃跑，红血时应移光标至宝可梦换人或战斗反击，禁止反复点逃跑。","hidden":false}]}'
        ),
        (
            "<think>\n"
            "1) Visual/Diff: 四格战斗菜单中光标仍位于右下角「►逃跑」，当前处于训练家对战且前排残血。\n"
            "2) Check: 训练家对战无法逃跑，反复按 a 确认逃跑没有进展且会陷入死循环。\n"
            "3) Decision: 按 left 将光标移到左侧「宝可梦」，切换状态健康的队友上场接管战斗。\n"
            "</think>\n"
            '{"mode":"act","action":{"op":"press_key","key":"left","repeat":1},"goalStatus":"in_progress",'
            '"rationale":"放弃无效逃跑，按左键选中宝可梦准备替换健康队友。","memoryNotes":[]}'
        ),
    ]
    up_chosen_variants = [
        (
            "<think>\n"
            "1) Visual/Diff: 画面停在四格战斗主菜单，我方红血且光标卡在右下角「►逃跑」。\n"
            "2) Check: 前序记忆明确记录训练家对战不能逃跑，再按 a 只会再次弹出禁逃提示。\n"
            "3) Decision: 按 up 先将光标向上移离「逃跑」进入上方选项，改用道具回复或切回战斗反击。\n"
            "</think>\n"
            '{"mode":"act","action":{"op":"press_key","key":"up","repeat":1},"goalStatus":"in_progress",'
            '"rationale":"训练家对战不可逃跑，按上键移离逃跑项改走背包回复或继续战斗。",'
            '"memoryNotes":[{"key":"trainer_no_flee","scope":"strategy","fact":"训练家对战不可逃跑，必须移开逃跑光标选择换人、道具或招式反击。","hidden":false}]}'
        ),
        (
            "<think>\n"
            "1) Visual/Diff: 训练家对战四格菜单中光标停在右下角「►逃跑」，重复点击无实质进展。\n"
            "2) Check: 已知与训练家对战禁止逃跑，继续按 a 属于无效循环操作。\n"
            "3) Decision: 按 up 移出右下角逃跑位前往上方「背包/战斗」区域，执行回复或输出。\n"
            "</think>\n"
            '{"mode":"act","action":{"op":"press_key","key":"up","repeat":1},"goalStatus":"in_progress",'
            '"rationale":"按上键移离无效的逃跑选项，改用道具或战斗推进对战。","memoryNotes":[]}'
        ),
    ]

    for idx, (si, turn, img_src, rej_raw) in enumerate(picked):
        obs_b = turn.get("observationBefore") or {}
        rendered_elems, _, _ = _render_raw_elements_block(obs_b)
        u_text = _build_raw_turn_user_prompt(
            turn=turn,
            is_pixel=True,
            enable_thinking=True,
            rendered_elems=rendered_elems,
            include_dual_frame=False,
            prompt_mode="v3.2",
        )
        rel_img = f"images/atomic/lhv1_leafgreen_vaccine/{img_src.name}"
        _link_or_copy(img_src, staging_dir / rel_img)
        use_left = (idx % 2 == 0)
        chosen_reply = (
            left_chosen_variants[(idx // 2) % len(left_chosen_variants)]
            if use_left
            else up_chosen_variants[(idx // 2) % len(up_chosen_variants)]
        )
        grp = f"lhv1_vaccine:trainer_no_flee:s{si:03d}"

        dpo_pair = convert_sample_to_v32(
            {
                "messages": [
                    {"role": "system", "content": ATOMIC_PIXEL_SYSTEM_PROMPT_V32},
                    {"role": "user", "content": u_text},
                    {"role": "assistant", "content": chosen_reply},
                ],
                "rejected_response": rej_raw,
                "images": [rel_img],
                "dpo_meta": {
                    "dpo_kind": "v32_onpolicy_trainer_battle_no_flee_pivot",
                    "v4_5_source": "lhv1_leafgreen_vaccine",
                    "prompt_format_version": "v3.2",
                    "diagnostic_policy": "advisory_progress",
                    "game_id": str(turn.get("gameId") or "pokemon_leafgreen"),
                    "step_index": si,
                    "chosen_pivot_key": "left" if use_left else "up",
                    "group_key": grp,
                },
            }
        )
        if not _has_residual_audit(dpo_pair) and audit_atomic_sample_m2_6(dpo_pair).get("ok"):
            dpo_out.append(dpo_pair)
            stats["vaccine_dpo_pairs"] += 1

            # Also emit up to `max_sft_pivots` (balanced 50% left / 50% up) chosen SFT positives
            if stats["vaccine_sft_pivots"] < int(max_sft_pivots):
                sft_row = convert_sample_to_v32(
                    {
                        "messages": [
                            {"role": "system", "content": ATOMIC_PIXEL_SYSTEM_PROMPT_V32},
                            {"role": "user", "content": u_text},
                            {"role": "assistant", "content": chosen_reply},
                        ],
                        "images": [rel_img],
                        "sash_meta": {
                            "stage": "atomic_v4",
                            "category": "blocked_pivot",
                            "source": "lhv1_onpolicy_trainer_no_flee_vaccine",
                            "v4_5_source": "lhv1_leafgreen_vaccine",
                            "surface": "pixel",
                            "tier": "tier2_escalated",
                            "prompt_format_version": "v3.2",
                            "diagnostic_policy": "advisory_progress",
                            "game_id": str(turn.get("gameId") or "pokemon_leafgreen"),
                            "step_index": si,
                            "chosen_pivot_key": "left" if use_left else "up",
                            "group_key": grp,
                        },
                    }
                )
                if not _has_residual_audit(sft_row) and audit_atomic_sample_m2_6(sft_row).get("ok"):
                    sft_out.append(sft_row)
                    stats["vaccine_sft_pivots"] += 1
                    if use_left:
                        stats["vaccine_sft_left"] += 1
                    else:
                        stats["vaccine_sft_up"] += 1

    return sft_out, dpo_out, stats


def assemble_v4_5_candidate_bundle(
    *,
    v44_staging: Path,
    m6_root: Path,
    c3b_export_dir: Path,
    staging_dir: Path,
    candidate_tar: Path,
    manifest_path: Path,
    lhv1_dir: Path | None = DEFAULT_LHV1_DIR,
    seed: int = 42,
) -> dict[str, Any]:
    """Build `v4_5_atomic_staging`, pack `.candidate.tar`, and run 100% zero-trust audit."""
    # Guardrail: refuse to ever touch live release target filenames here!
    if candidate_tar.name in ("atomic_v4_5_bundle.tar", "atomic_v4_5_bundle.tar.sha256"):
        raise ValueError(f"Refusing to write release trigger path directly: {candidate_tar}")

    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    drop_stats: Counter[str] = Counter()
    source_stats_train: Counter[str] = Counter()
    source_stats_val: Counter[str] = Counter()

    # ------------------------------------------------------------------
    # 1. Baseline V4.4 -> V4.5 (v3.2) SFT upgrade + purge
    # ------------------------------------------------------------------
    def _clean_v44_sft_split(filename: str, is_train: bool, *, track_val_fast: bool = False) -> list[dict[str, Any]]:
        rows = _load_jsonl(v44_staging / filename)
        out: list[dict[str, Any]] = []
        for r in rows:
            meta = r.get("sash_meta") or r.get("meta") or {}
            gk = str(meta.get("group_key") or "")
            cat = str(meta.get("category") or "")
            if cat == "decision_audit" or "curriculum_audit" in gk:
                drop_stats[f"{filename}:decision_audit"] += 1
                continue
            if any(tok in gk for tok in DROP_HISTORICAL_HEGEMONY_GROUPS):
                drop_stats[f"{filename}:historical_losing_hegemony"] += 1
                continue
            c = convert_sample_to_v32(r)
            if _has_residual_audit(c):
                drop_stats[f"{filename}:residual_audit_text"] += 1
                continue
            if not audit_atomic_sample_m2_6(c).get("ok"):
                drop_stats[f"{filename}:m2_6_fail"] += 1
                continue
            if not _copy_referenced_images(c, src_root=v44_staging, dst_root=staging_dir):
                drop_stats[f"{filename}:missing_image"] += 1
                continue
            src_label = str((c.get("sash_meta") or {}).get("v4_4_source") or (c.get("sash_meta") or {}).get("source") or "v4_4_baseline")
            if is_train:
                source_stats_train[f"v44_v32:{src_label}"] += 1
            elif track_val_fast:
                source_stats_val[f"v44_v32:{src_label}"] += 1
            out.append(c)
        return out

    train_rows = _clean_v44_sft_split("atomic_v4_train.jsonl", is_train=True)
    val_fast_rows = _clean_v44_sft_split("atomic_v4_val.jsonl", is_train=False, track_val_fast=True)
    val_full_rows = _clean_v44_sft_split("atomic_v4_val_full.jsonl", is_train=False, track_val_fast=False)

    # ------------------------------------------------------------------
    # 2. Signed-off M6 v3.2 Live Trajectories (M6-2, M6-3 win/loss, M6-4B)
    # ------------------------------------------------------------------
    m6_2_dir = m6_root / "m6-2-pixel-t1-t5-v32"
    m6_3_win_dir = m6_root / "m6-3-hegemony-v32-gemini"
    m6_3_loss_dir = m6_root / "m6-3-hegemony-v32-local"
    m6_4b_dir = m6_root / "m6-4b-trials-of-innocence-courtroom"

    m6_losing_records: list[dict[str, Any]] = []
    m6_win_pool_for_dpo: list[dict[str, Any]] = []
    m6_upsample: dict[str, int] = {}

    # 2a) M6-2 Pokemon 5/5 (2x weight)
    if m6_2_dir.is_dir():
        st2: dict[str, int] = defaultdict(int)
        s2, _ = _extract_raw_turn_samples(
            [m6_2_dir],
            staging_dir,
            stats=st2,
            prompt_mode="v3.2",
            outcome_gate=True,
            filter_reversible_fidget=True,
            losing_records_out=m6_losing_records,
        )
        clean_s2: list[dict[str, Any]] = []
        for row in s2:
            c = convert_sample_to_v32(row)
            if _has_residual_audit(c) or not audit_atomic_sample_m2_6(c).get("ok"):
                drop_stats["m6_2:rejected"] += 1
                continue
            c.setdefault("sash_meta", {})["v4_5_source"] = "m6_2_pixel_t1_t5_v32"
            clean_s2.append(c)
        m6_win_pool_for_dpo.extend(clean_s2)
        for rep in range(2):
            for c in clean_s2:
                copy_row = json.loads(json.dumps(c))
                copy_row["sash_meta"]["upsample_copy"] = rep
                train_rows.append(copy_row)
                source_stats_train["m6_2_pixel_t1_t5_v32"] += 1
        m6_upsample["m6_2_pixel_t1_t5_v32_unique"] = len(clean_s2)
        m6_upsample["m6_2_pixel_t1_t5_v32_2x_emitted"] = len(clean_s2) * 2
        m6_upsample["m6_2_fidget_stripped"] = int(st2.get("skipped_reversible_fidget", 0))

    # 2b) M6-3 Hegemony 9:3 full win (3x weight) + M6-3 local 0:11 loss (DPO negatives ONLY!)
    if m6_3_win_dir.is_dir():
        st3w: dict[str, int] = defaultdict(int)
        s3w, _ = _extract_raw_turn_samples(
            [m6_3_win_dir],
            staging_dir,
            stats=st3w,
            prompt_mode="v3.2",
            outcome_gate=True,
            filter_reversible_fidget=True,
            losing_records_out=m6_losing_records,
        )
        clean_s3w: list[dict[str, Any]] = []
        for row in s3w:
            c = convert_sample_to_v32(row)
            if _has_residual_audit(c) or not audit_atomic_sample_m2_6(c).get("ok"):
                drop_stats["m6_3_win:rejected"] += 1
                continue
            c.setdefault("sash_meta", {})["v4_5_source"] = "m6_3_hegemony_v32_gemini_win"
            clean_s3w.append(c)
        m6_win_pool_for_dpo.extend(clean_s3w)
        for rep in range(3):
            for c in clean_s3w:
                copy_row = json.loads(json.dumps(c))
                copy_row["sash_meta"]["upsample_copy"] = rep
                train_rows.append(copy_row)
                source_stats_train["m6_3_hegemony_v32_gemini_win"] += 1
        m6_upsample["m6_3_hegemony_win_unique"] = len(clean_s3w)
        m6_upsample["m6_3_hegemony_win_3x_emitted"] = len(clean_s3w) * 3
        m6_upsample["m6_3_hegemony_win_fidget_stripped"] = int(st3w.get("skipped_reversible_fidget", 0))

    if m6_3_loss_dir.is_dir():
        st3l: dict[str, int] = defaultdict(int)
        s3l, _ = _extract_raw_turn_samples(
            [m6_3_loss_dir],
            staging_dir,
            stats=st3l,
            prompt_mode="v3.2",
            outcome_gate=True,
            filter_reversible_fidget=True,
            losing_records_out=m6_losing_records,
        )
        assert len(s3l) == 0, f"m6-3-hegemony-v32-local MUST emit 0 SFT positives under outcome_gate=True, got {len(s3l)}"
        m6_upsample["m6_3_hegemony_loss_sft_blocked_turns"] = int(st3l.get("skipped_outcome_gate_turns", 0))

    # 2c) M6-4B Trials of Innocence courtroom (explicit milestone whitelist, uiChanged=False stripped,
    #     4x on `memory.search_narrative` tool_calls, 3x on courtroom deduction / evidence presentation)
    if m6_4b_dir.is_dir():
        unchanged_steps = _load_m64b_ui_unchanged_steps(m6_4b_dir)
        st4b: dict[str, int] = defaultdict(int)
        s4b, _ = _extract_raw_turn_samples(
            [m6_4b_dir],
            staging_dir,
            stats=st4b,
            prompt_mode="v3.2",
            outcome_gate=False,  # Explicit audited milestone breakthrough whitelist (`5/5` stars first testimony)
            filter_reversible_fidget=True,
            losing_records_out=m6_losing_records,
        )
        tool_call_steps: set[int] = set()
        for row in s4b:
            asst = str(row["messages"][-1]["content"])
            if "memory.search_narrative" in asst and '"tool_call"' in asst.replace(" ", ""):
                step_i = int((row.get("sash_meta") or {}).get("step_index") or -1)
                if step_i > 0:
                    tool_call_steps.add(step_i)

        m64b_unique = 0
        m64b_emitted = 0
        m64b_search_emitted = 0
        m64b_evidence_emitted = 0
        for row in s4b:
            c = convert_sample_to_v32(row)
            meta = c.setdefault("sash_meta", {})
            step_i = int(meta.get("step_index") or -1)
            asst = str(c["messages"][-1]["content"])
            is_search_tool = "memory.search_narrative" in asst and '"tool_call"' in asst.replace(" ", "")
            # Filter uiChanged=False empty clicks (never drop search_narrative tool_call itself)
            if not is_search_tool and step_i in unchanged_steps:
                drop_stats["m6_4b:ui_unchanged_empty_click"] += 1
                continue
            if _has_residual_audit(c) or not audit_atomic_sample_m2_6(c).get("ok"):
                drop_stats["m6_4b:rejected"] += 1
                continue
            is_evidence_or_post_search = (step_i in tool_call_steps) or any(
                kw in asst for kw in COURTROOM_EVIDENCE_KEYWORDS
            )
            if is_search_tool:
                weight = 4
                sub_tag = "m6_4b_courtroom_search_narrative_4x"
            elif is_evidence_or_post_search:
                weight = 3
                sub_tag = "m6_4b_courtroom_evidence_3x"
            else:
                weight = 1
                sub_tag = "m6_4b_courtroom_base_1x"
            meta["v4_5_source"] = "m6_4b_trials_of_innocence_courtroom"
            meta["m6_4b_tier_weight"] = weight
            meta["m6_4b_bucket"] = sub_tag
            m64b_unique += 1
            for rep in range(weight):
                copy_row = json.loads(json.dumps(c))
                copy_row["sash_meta"]["upsample_copy"] = rep
                train_rows.append(copy_row)
                source_stats_train["m6_4b_trials_of_innocence_courtroom"] += 1
                m64b_emitted += 1
                if is_search_tool:
                    m64b_search_emitted += 1
                elif is_evidence_or_post_search:
                    m64b_evidence_emitted += 1

        m6_upsample["m6_4b_unique_kept"] = m64b_unique
        m6_upsample["m6_4b_total_emitted"] = m64b_emitted
        m6_upsample["m6_4b_search_narrative_4x_emitted"] = m64b_search_emitted
        m6_upsample["m6_4b_evidence_deduction_3x_emitted"] = m64b_evidence_emitted
        m6_upsample["m6_4b_fidget_stripped"] = int(st4b.get("skipped_reversible_fidget", 0))

    # 2d) LHV-1 300-step LeafGreen Trainer-Battle No-Flee On-Policy Vaccine
    lhv1_vaccine_dpo: list[dict[str, Any]] = []
    lhv1_vaccine_stats: dict[str, int] = {}
    if lhv1_dir is not None and lhv1_dir.is_dir():
        lhv1_sft, lhv1_vaccine_dpo, lhv1_vaccine_stats = extract_lhv1_trainer_no_flee_vaccine(
            lhv1_dir=lhv1_dir,
            staging_dir=staging_dir,
            max_dpo_pairs=24,
            max_sft_pivots=16,
        )
        for row in lhv1_sft:
            train_rows.append(row)
            source_stats_train["lhv1_leafgreen_vaccine"] += 1
        m6_upsample["lhv1_vaccine"] = lhv1_vaccine_stats

    # ------------------------------------------------------------------
    # 3. Channel 3b v2 Bilibili Pixel Package (`exports_v32_gated`)
    # ------------------------------------------------------------------
    c3b_train_in = _load_jsonl(c3b_export_dir / "walkthrough_v32_train.jsonl")
    c3b_val_in = _load_jsonl(c3b_export_dir / "walkthrough_v32_val.jsonl")
    if not c3b_train_in:
        raise FileNotFoundError(f"Channel 3b v2 train JSONL missing or empty under {c3b_export_dir}")

    c3b_train_added = 0
    c3b_val_added = 0
    c3b_game_counts: Counter[str] = Counter()
    c3b_ocr_present = 0
    for split_name, src_rows, dst_list in (
        ("train", c3b_train_in, train_rows),
        ("val", c3b_val_in, val_fast_rows),
    ):
        for r in src_rows:
            c = convert_sample_to_v32(r)
            meta = c.setdefault("sash_meta", {})
            assert meta.get("coord_space") == "pixel", f"Channel 3b v2 row not pixel coord_space: {meta.get('coord_space')}"
            if meta.get("view_mode") == "tournament_ob":
                assert bool(meta.get("spectator_masked")), f"OB row missing spectator_masked=True: {meta.get('run_id')}"
            assert not _has_residual_audit(c), "Channel 3b v2 row leaked audit token"
            assert audit_atomic_sample_m2_6(c).get("ok"), "Channel 3b v2 row failed M2-6 audit"
            ok_img = _copy_referenced_images(
                c,
                src_root=c3b_export_dir,
                dst_root=staging_dir,
                rel_prefix="images/channel3b_v2",
            )
            assert ok_img, f"Channel 3b v2 image missing for {c.get('images')}"
            meta["v4_5_source"] = f"channel3b_v2_{meta.get('game_id', 'unknown')}"
            dst_list.append(c)
            if split_name == "val":
                val_full_rows.append(json.loads(json.dumps(c)))
                c3b_val_added += 1
                source_stats_val[meta["v4_5_source"]] += 1
            else:
                c3b_train_added += 1
                source_stats_train[meta["v4_5_source"]] += 1
            c3b_game_counts[str(meta.get("game_id") or "unknown")] += 1
            if meta.get("has_ocr"):
                c3b_ocr_present += 1

    # Shuffle train deterministically
    rng.shuffle(train_rows)

    # ------------------------------------------------------------------
    # 4. DPO Assembly: Cleaned V4.4 v3.2 DPO + M6 Outcome-Progress DPO
    # ------------------------------------------------------------------
    sft_val_groups = {_get_group_key(r) for r in (*val_fast_rows, *val_full_rows) if _get_group_key(r)}

    def _clean_v44_dpo_split(filename: str, *, exclude_groups: set[str]) -> list[dict[str, Any]]:
        rows = _load_jsonl(v44_staging / filename)
        out: list[dict[str, Any]] = []
        for r in rows:
            dm = r.get("dpo_meta") or r.get("meta") or {}
            dk = str(dm.get("dpo_kind") or dm.get("reason") or "").lower()
            if any(tok in dk for tok in AUDIT_DPO_KIND_TOKENS):
                drop_stats[f"{filename}:audit_dpo_kind"] += 1
                continue
            gk = _get_group_key(r)
            if gk and gk in exclude_groups:
                drop_stats[f"{filename}:group_overlap"] += 1
                continue
            c = convert_sample_to_v32(r)
            if _has_residual_audit(c):
                drop_stats[f"{filename}:residual_audit_text"] += 1
                continue
            if not _copy_referenced_images(c, src_root=v44_staging, dst_root=staging_dir):
                drop_stats[f"{filename}:missing_image"] += 1
                continue
            out.append(c)
        return out

    dpo_val_rows = _clean_v44_dpo_split("atomic_v4_4_dpo_val.jsonl", exclude_groups=set())
    dpo_val_groups = {_get_group_key(r) for r in dpo_val_rows if _get_group_key(r)}
    dpo_train_rows = _clean_v44_dpo_split(
        "atomic_v4_4_dpo.jsonl",
        exclude_groups=sft_val_groups | dpo_val_groups,
    )

    m6_outcome_dpo_raw = build_outcome_progress_dpo_from_samples(
        winning_samples=m6_win_pool_for_dpo,
        losing_turn_records=m6_losing_records,
        prompt_mode="v3.2",
        max_pairs=260,
        seed=seed,
        exclude_group_keys=sft_val_groups | dpo_val_groups,
    )
    m6_outcome_dpo_kept = 0
    for p in m6_outcome_dpo_raw:
        c = convert_sample_to_v32(p)
        if _has_residual_audit(c):
            drop_stats["m6_outcome_dpo:residual_audit"] += 1
            continue
        # Ensure images already reside in staging_dir
        if not all((staging_dir / str(img).lstrip("/")).is_file() for img in (c.get("images") or [])):
            drop_stats["m6_outcome_dpo:missing_image"] += 1
            continue
        dm = c.setdefault("dpo_meta", {})
        dm["v4_5_source"] = "m6_outcome_progress_dpo"
        dm.setdefault("dpo_kind", "m6_outcome_progress_vs_fidget_or_loss")
        dpo_train_rows.append(c)
        m6_outcome_dpo_kept += 1

    lhv1_dpo_kept = 0
    for p in lhv1_vaccine_dpo:
        gk = _get_group_key(p)
        if gk and gk in (sft_val_groups | dpo_val_groups):
            continue
        if not all((staging_dir / str(img).lstrip("/")).is_file() for img in (p.get("images") or [])):
            drop_stats["lhv1_vaccine_dpo:missing_image"] += 1
            continue
        dpo_train_rows.append(p)
        lhv1_dpo_kept += 1

    rng.shuffle(dpo_train_rows)

    # ------------------------------------------------------------------
    # 5. Write JSONLs into staging_dir
    # ------------------------------------------------------------------
    _write_jsonl(staging_dir / "atomic_v4_train.jsonl", train_rows)
    _write_jsonl(staging_dir / "atomic_v4_val.jsonl", val_fast_rows)
    _write_jsonl(staging_dir / "atomic_v4_val_full.jsonl", val_full_rows)
    _write_jsonl(staging_dir / "atomic_v4_5_dpo.jsonl", dpo_train_rows)
    _write_jsonl(staging_dir / "atomic_v4_5_dpo_val.jsonl", dpo_val_rows)

    # ------------------------------------------------------------------
    # 6. Pre-pack Zero-Trust Invariants Check
    # ------------------------------------------------------------------
    sft_train_groups = {_get_group_key(r) for r in train_rows if _get_group_key(r)}
    dpo_train_groups = {_get_group_key(r) for r in dpo_train_rows if _get_group_key(r)}
    train_val_overlap = len(sft_train_groups & sft_val_groups)
    dpo_train_sft_val_overlap = len(dpo_train_groups & sft_val_groups)
    dpo_train_dpo_val_overlap = len(dpo_train_groups & dpo_val_groups)

    assert train_val_overlap == 0, f"train/val group overlap detected: {train_val_overlap}"
    assert dpo_train_sft_val_overlap == 0, f"dpo_train/sft_val overlap detected: {dpo_train_sft_val_overlap}"
    assert dpo_train_dpo_val_overlap == 0, f"dpo_train/dpo_val overlap detected: {dpo_train_dpo_val_overlap}"

    # Verify 0 decisionAudit residuals & 100% M2-6 pass across all splits
    audit_resid_total = 0
    for rows_chk in (train_rows, val_fast_rows, val_full_rows, dpo_train_rows, dpo_val_rows):
        for r in rows_chk:
            if _has_residual_audit(r):
                audit_resid_total += 1
    assert audit_resid_total == 0, f"Residual decisionAudit tokens found: {audit_resid_total}"

    m26_pass_train = sum(1 for r in train_rows if audit_atomic_sample_m2_6(r).get("ok"))
    m26_pass_val = sum(1 for r in val_fast_rows if audit_atomic_sample_m2_6(r).get("ok"))
    assert m26_pass_train == len(train_rows), f"M2-6 train mismatch: {m26_pass_train}/{len(train_rows)}"
    assert m26_pass_val == len(val_fast_rows), f"M2-6 val mismatch: {m26_pass_val}/{len(val_fast_rows)}"

    # Gather rich distributions
    op_dist = Counter(_extract_reply_op_or_tool(r["messages"][-1]["content"]) for r in train_rows)
    surf_dist = Counter(str((r.get("sash_meta") or {}).get("surface") or "unknown") for r in train_rows)
    tier_dist = Counter(str((r.get("sash_meta") or {}).get("tier") or "unknown") for r in train_rows)
    dpo_kind_dist = Counter(
        str((r.get("dpo_meta") or r.get("meta") or {}).get("dpo_kind") or "unknown") for r in dpo_train_rows
    )
    dpo_val_kind_dist = Counter(
        str((r.get("dpo_meta") or r.get("meta") or {}).get("dpo_kind") or "unknown") for r in dpo_val_rows
    )

    # Collect unique referenced images
    referenced_imgs: set[str] = set()
    for rows_chk in (train_rows, val_fast_rows, val_full_rows, dpo_train_rows, dpo_val_rows):
        for r in rows_chk:
            for img in r.get("images") or []:
                referenced_imgs.add(str(img).replace("\\", "/").lstrip("/"))

    c3b_total = c3b_train_added + c3b_val_added
    sft_total_train_val = len(train_rows) + len(val_fast_rows)
    c3b_share_pct = round(100.0 * c3b_total / float(max(1, sft_total_train_val)), 2)

    manifest: dict[str, Any] = {
        "schemaVersion": "atomic_v4_5_v3_2_bundle.v1",
        "built_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "promptFormatVersion": "v3.2",
        "diagnosticPolicy": "advisory_progress",
        "tuningHash": "rev-cb980751",
        "kernelCommit": "d183fc5387aa8f899be63f33bde35c0df1470ca9",
        "compatible_with": (
            "run_qwen4_v4_atomic.py --bundle-tar atomic_v4_5_bundle.tar "
            "--enable-dpo --dpo-jsonl atomic_v4_5_dpo.jsonl --dpo-val-jsonl atomic_v4_5_dpo_val.jsonl "
            "--dpo-merge-sft-before-dpo --dpo-rpo-alpha 0.2 --dpo-lr 2.5e-6 "
            "--dpo-save-steps 25 --dpo-eval-steps 25 --dpo-load-best-model-at-end"
        ),
        "counts": {
            "train_total": len(train_rows),
            "train_v3_2_pct": 100.0,
            "val_fast_total": len(val_fast_rows),
            "val_full_total": len(val_full_rows),
            "dpo_train_total": len(dpo_train_rows),
            "dpo_train_m6_outcome_progress": m6_outcome_dpo_kept,
            "dpo_train_lhv1_no_flee_vaccine": lhv1_dpo_kept,
            "dpo_val_total": len(dpo_val_rows),
            "channel3b_v2_train": c3b_train_added,
            "channel3b_v2_val": c3b_val_added,
            "channel3b_v2_total": c3b_total,
            "channel3b_v2_share_pct": c3b_share_pct,
            "channel3b_v2_by_game": dict(c3b_game_counts),
            "channel3b_v2_ocr_present": c3b_ocr_present,
            "train_val_group_overlap": train_val_overlap,
            "dpo_train_val_sft_overlap": dpo_train_sft_val_overlap,
            "dpo_train_dpo_val_overlap": dpo_train_dpo_val_overlap,
            "decision_audit_residuals": audit_resid_total,
            "m2_6_train_pass": f"{m26_pass_train}/{len(train_rows)}",
            "m2_6_val_pass": f"{m26_pass_val}/{len(val_fast_rows)}",
            "total_unique_referenced_images": len(referenced_imgs),
        },
        "m6_ingestion_breakdown": m6_upsample,
        "drop_stats": dict(sorted(drop_stats.items())),
        "distributions": {
            "train_by_source": dict(source_stats_train.most_common()),
            "val_fast_by_source": dict(source_stats_val.most_common()),
            "train_by_surface": dict(surf_dist.most_common()),
            "train_by_tier": dict(tier_dist.most_common()),
            "train_by_action_op": dict(op_dist.most_common()),
            "dpo_train_by_kind": dict(dpo_kind_dist.most_common()),
            "dpo_val_by_kind": dict(dpo_val_kind_dist.most_common()),
        },
    }

    # Write manifest inside staging dir before tarring
    staging_manifest = staging_dir / "atomic_v4_5_manifest.json"
    staging_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # 7. Pack candidate TAR (strict REGTYPE, zero symlinks, dereference=True)
    # ------------------------------------------------------------------
    tmp_tar = candidate_tar.with_name(f".{candidate_tar.name}.tmp.{os.getpid()}")
    top_json_files = [
        "atomic_v4_train.jsonl",
        "atomic_v4_val.jsonl",
        "atomic_v4_val_full.jsonl",
        "atomic_v4_5_dpo.jsonl",
        "atomic_v4_5_dpo_val.jsonl",
        "atomic_v4_5_manifest.json",
    ]
    with tarfile.open(tmp_tar, "w", dereference=True) as tf:
        for fn in top_json_files:
            tf.add(staging_dir / fn, arcname=fn)
        for rel_img in sorted(referenced_imgs):
            img_p = staging_dir / rel_img
            assert img_p.is_file() and img_p.stat().st_size > 0, f"Broken image before tar: {img_p}"
            tf.add(img_p, arcname=rel_img)
    os.replace(tmp_tar, candidate_tar)

    # ------------------------------------------------------------------
    # 8. Post-pack Zero-Trust Tar Integrity Verification (read back tar!)
    # ------------------------------------------------------------------
    tar_img_members: dict[str, int] = {}
    tar_non_reg = 0
    tar_zero_byte = 0
    with tarfile.open(candidate_tar, "r") as tf:
        for m in tf.getmembers():
            if not m.isfile() or m.type != tarfile.REGTYPE:
                tar_non_reg += 1
            if m.size <= 0 and not m.name.endswith(".jsonl"):
                tar_zero_byte += 1
            if m.name.startswith("images/"):
                tar_img_members[m.name] = int(m.size)

    missing_in_tar = [rel for rel in referenced_imgs if rel not in tar_img_members or tar_img_members[rel] <= 0]
    assert tar_non_reg == 0, f"Candidate tar contains {tar_non_reg} non-REGTYPE entries!"
    assert tar_zero_byte == 0, f"Candidate tar contains {tar_zero_byte} zero-byte files!"
    assert not missing_in_tar, f"Candidate tar missing {len(missing_in_tar)} referenced images: {missing_in_tar[:5]}"

    size_bytes = int(candidate_tar.stat().st_size)
    sha256_hex = _sha256_file(candidate_tar)
    manifest["archive"] = {
        "candidate_path": str(candidate_tar),
        "filename": candidate_tar.name,
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / float(1024 * 1024), 2),
        "sha256": sha256_hex,
        "tar_verified_regtype_images": len(tar_img_members),
        "tar_non_regtype_count": tar_non_reg,
        "tar_zero_byte_count": tar_zero_byte,
        "tar_missing_referenced_images": len(missing_in_tar),
        "release_valve_triggered": False,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Assemble & verify V4.5 (v3.2) candidate bundle tar")
    parser.add_argument("--v44-staging", default=str(DEFAULT_V44_STAGING))
    parser.add_argument("--m6-root", default=str(DEFAULT_M6_ROOT))
    parser.add_argument("--lhv1-dir", default=str(DEFAULT_LHV1_DIR))
    parser.add_argument("--c3b-export-dir", default=str(DEFAULT_C3B_EXPORT))
    parser.add_argument("--staging-dir", default=str(DEFAULT_STAGING_DIR))
    parser.add_argument("--candidate-tar", default=str(DEFAULT_CANDIDATE_TAR))
    parser.add_argument("--manifest-json", default=str(DEFAULT_MANIFEST_JSON))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    mf = assemble_v4_5_candidate_bundle(
        v44_staging=Path(args.v44_staging),
        m6_root=Path(args.m6_root),
        lhv1_dir=Path(args.lhv1_dir) if args.lhv1_dir else None,
        c3b_export_dir=Path(args.c3b_export_dir),
        staging_dir=Path(args.staging_dir),
        candidate_tar=Path(args.candidate_tar),
        manifest_path=Path(args.manifest_json),
        seed=int(args.seed),
    )
    print(json.dumps(mf["counts"], ensure_ascii=False, indent=2))
    print(json.dumps(mf["archive"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
