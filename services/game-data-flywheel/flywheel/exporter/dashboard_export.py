"""Export flywheel samples for Visual Evaluation Dashboard audit and sync reviews back."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

from flywheel.action_dsl import validate_action_dsl
from flywheel.config import FlywheelConfig
from flywheel.db import FlywheelDB, utc_now_iso


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _flywheel_review_template() -> dict[str, Any]:
    return {
        "id": "flywheel-annotation-audit-v1",
        "label": "多游戏飞轮标注抽检",
        "taskKind": "gameplay",
        "description": "核验自动标注的局面理解、逆向思考质量（无剧透）、动作坐标与前后画面一致性。",
        "dimensions": [
            {
                "id": "scene-reading",
                "label": "画面理解",
                "description": "是否准确识别游戏状态、UI文字或角色位置。",
            },
            {
                "id": "thought-quality",
                "label": "思考质量",
                "description": "思考是否简洁合理且不包含后见之明剧透。",
            },
            {
                "id": "action-grounding",
                "label": "动作定位",
                "description": "ACT DSL 指令、按键或归一化坐标是否精确匹配意图。",
            },
            {
                "id": "outcome-match",
                "label": "前后一致性",
                "description": "执行前后画面变化是否符合预期结果与质量门禁判定。",
            },
        ],
    }


def export_to_dashboard(
    *,
    db: FlywheelDB,
    cfg: FlywheelConfig,
    batch_id: str,
    statuses: tuple[str, ...] = ("warn", "pass"),
    limit: int = 100,
) -> dict[str, Any]:
    """Write a generic-jsonl Visual Evaluation Dashboard bundle under tmp/airi-vision-runs."""
    safe_batch = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in batch_id.strip())
    if not safe_batch:
        safe_batch = "latest"
    run_id = safe_batch if safe_batch.startswith("flywheel-") else f"flywheel-{safe_batch}"
    run_dir = cfg.dashboard_runs_root / run_id
    screens_dir = run_dir / "screens"
    screens_dir.mkdir(parents=True, exist_ok=True)

    rows = db.query_dashboard_candidates(statuses=statuses, limit=min(limit, 1500))
    template = _flywheel_review_template()
    cases_lines: list[str] = []

    warn_cnt = 0
    pass_cnt = 0
    genres: set[str] = set()

    for idx, row in enumerate(rows):
        ep_id = str(row["episode_id"])
        seq = int(row["seq"])
        raw_dir = Path(row["raw_dir"])
        src_b = raw_dir / str(row["frame_before"])
        src_a = raw_dir / str(row["frame_after"])
        if not src_b.is_file() or not src_a.is_file():
            continue

        rel_b = f"screens/{ep_id}_{seq:04d}_before.jpg"
        rel_a = f"screens/{ep_id}_{seq:04d}_after.jpg"
        _link_or_copy(src_b, run_dir / rel_b)
        _link_or_copy(src_a, run_dir / rel_a)

        genre = str(row["genre"])
        game_id = str(row["game_id"])
        source = str(row["source"])
        genres.add(genre)

        verify_status = str(row.get("verify_status") or "pending")
        if verify_status == "warn":
            warn_cnt += 1
        elif verify_status == "pass":
            pass_cnt += 1

        try:
            reasons = json.loads(row.get("verify_reasons_json") or "[]")
        except json.JSONDecodeError:
            reasons = []
        try:
            tags = json.loads(row.get("tags_json") or "[]")
        except json.JSONDecodeError:
            tags = []
        try:
            meta = json.loads(row.get("meta_json") or "{}")
        except json.JSONDecodeError:
            meta = {}

        action_dsl = str(row["action_dsl"])
        try:
            parsed = validate_action_dsl(action_dsl)
            act_name = parsed.kind
            act_args: dict[str, Any] = {"dsl": parsed.canonical}
            if parsed.keys:
                act_args["keys"] = list(parsed.keys)
            if parsed.primary_point is not None:
                act_args["xy"] = list(parsed.primary_point)
        except ValueError:
            act_name = "invalid"
            act_args = {"dsl": action_dsl}

        step_mode = str(row.get("step_mode") or "instant")
        thought = str(row.get("thought_text") or "").strip()
        expected = str(row.get("expected_outcome") or "推进当前状态").strip()
        observed = str(row.get("observed_outcome") or f"diff={float(row.get('screen_diff', 0.0)):.4f}").strip()
        conf = row.get("confidence")
        model_score = round(float(conf) * 10.0, 1) if conf is not None else None

        case_obj = {
            "id": f"{ep_id}:{seq:04d}",
            "sequence": idx + 1,
            "title": f"[{genre}] {game_id} · step {seq} ({step_mode})",
            "taskKind": "gameplay",
            "lane": genre,
            "timestampMs": int(row["ts_ms"]),
            "observation": {
                "summary": f"来源={source}, 游戏={game_id}, 画面差异度={float(row.get('screen_diff', 0.0)):.4f}",
                "progression": str(meta.get("goal") or "")[:160],
                "facts": [f"动作模式: {step_mode}", f"执行指令: {action_dsl}"],
                "uncertainties": reasons if verify_status == "warn" else [],
                "forbiddenClaims": ["thought 中禁止出现基于执行后画面的剧透描述"],
            },
            "output": {
                "kind": "action",
                "label": "思考与动作" if step_mode == "think" else "Instant 动作",
                "text": thought or f"(Instant 模式直出) {action_dsl}",
                "model": str(row.get("teacher_model") or "unannotated"),
                "action": {
                    "name": act_name,
                    "arguments": act_args,
                    "expectedResult": expected,
                },
                "metadata": {"stepMode": step_mode, "confidence": conf},
            },
            "outcome": {
                "status": "complete" if verify_status == "pass" else "partial",
                "expected": expected,
                "observed": observed,
            },
            "evidence": [
                {
                    "id": "before",
                    "kind": "supporting-frame",
                    "label": "执行前",
                    "summary": "动作触发前游戏画面",
                    "timestampMs": int(row["ts_ms"]),
                    "image": {"relativePath": rel_b, "mimeType": "image/jpeg"},
                    "metadata": {},
                },
                {
                    "id": "after",
                    "kind": "anchor-frame",
                    "label": "执行后",
                    "summary": "动作执行后结果画面",
                    "timestampMs": int(row["ts_ms"]) + 300,
                    "image": {"relativePath": rel_a, "mimeType": "image/jpeg"},
                    "metadata": {},
                },
            ],
            "anchorEvidenceId": "after",
            "automatedChecks": [
                {
                    "id": "action-syntax",
                    "label": "DSL 语法校验",
                    "status": "fail" if act_name == "invalid" else "pass",
                },
                {
                    "id": "quality-gate",
                    "label": "质量门禁",
                    "status": "pass" if verify_status == "pass" else "warning",
                    "detail": ", ".join(reasons),
                },
            ],
            "review": {
                "status": "unreviewed",
                "model": {
                    "reviewer": str(row.get("teacher_model") or "quality-gate"),
                    "overall": model_score,
                    "dimensions": {},
                    "notes": ", ".join(reasons),
                },
                "human": {
                    "reviewer": "",
                    "overall": None,
                    "dimensions": {},
                    "notes": "",
                },
                "issueTags": reasons if verify_status == "warn" else [],
                "conclusion": "",
            },
            "tags": list(dict.fromkeys([genre, source, step_mode, *tags])),
            "metadata": {
                "episode_id": ep_id,
                "seq": seq,
                "genre": genre,
                "game_id": game_id,
                "source": source,
            },
        }
        cases_lines.append(json.dumps(case_obj, ensure_ascii=False))

    (run_dir / "visual-evaluation-cases.jsonl").write_text(
        ("\n".join(cases_lines) + "\n") if cases_lines else "",
        encoding="utf-8",
    )

    now = utc_now_iso()
    manifest = {
        "schemaVersion": 1,
        "title": f"Flywheel 标注抽检 · {safe_batch}",
        "taskKind": "gameplay",
        "state": "complete" if cases_lines else "partial",
        "sourceLabel": "game-data-flywheel",
        "startedAt": now,
        "updatedAt": now,
        "casesFile": "visual-evaluation-cases.jsonl",
        "template": template,
        "metrics": [
            {"id": "exported", "label": "导出抽检样本", "value": len(cases_lines)},
            {"id": "warn", "label": "待重点复核 (warn)", "value": warn_cnt, "tone": "warning" if warn_cnt else "neutral"},
            {"id": "pass", "label": "自动通过 (pass)", "value": pass_cnt, "tone": "positive"},
            {"id": "genres", "label": "覆盖品类", "value": ", ".join(sorted(genres)) or "-"},
        ],
        "pipeline": [
            {"id": "collect", "label": "多源采集", "state": "complete", "count": len(cases_lines)},
            {"id": "annotate", "label": "逆向思考标注", "state": "complete", "count": len(cases_lines)},
            {"id": "gate", "label": "质量门禁", "state": "complete" if warn_cnt == 0 else "partial", "count": pass_cnt},
        ],
        "tags": ["flywheel", *sorted(genres)],
    }
    (run_dir / "visual-evaluation.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "cases_exported": len(cases_lines),
        "warn": warn_cnt,
        "pass": pass_cnt,
    }


def sync_dashboard_reviews(*, db: FlywheelDB, run_dir: Path) -> dict[str, int]:
    """Sync human verdicts from `visual-evaluation-review.json` back into SQLite."""
    review_path = run_dir / "visual-evaluation-review.json"
    if not review_path.is_file():
        return {"synced": 0, "approved": 0, "rejected": 0, "skipped_unreviewed": 0}

    doc = json.loads(review_path.read_text(encoding="utf-8"))
    cases = doc.get("cases", {})
    stats = {"synced": 0, "approved": 0, "rejected": 0, "skipped_unreviewed": 0}

    for case_id, rev in cases.items():
        if not isinstance(rev, dict) or ":" not in case_id:
            continue
        status = str(rev.get("status") or "unreviewed").strip().lower()
        if status == "unreviewed":
            stats["skipped_unreviewed"] += 1
            continue

        ep_id, seq_str = case_id.rsplit(":", 1)
        try:
            seq = int(seq_str)
        except ValueError:
            continue

        if status in ("approved", "pass"):
            human_status = "pass"
            stats["approved"] += 1
        elif status in ("rejected", "needs-work"):
            human_status = "reject"
            stats["rejected"] += 1
        else:
            stats["skipped_unreviewed"] += 1
            continue

        conclusion = str(rev.get("conclusion") or "").strip()[:120]
        reason = f"human:{status}" + (f"({conclusion})" if conclusion else "")
        if db.sync_human_review(ep_id, seq, human_status, reason):
            stats["synced"] += 1

    return stats
