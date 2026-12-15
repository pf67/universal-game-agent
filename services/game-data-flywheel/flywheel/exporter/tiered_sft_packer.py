"""Pack `airi-tiered` benchmark traces (Tier 1 direct + Tier 2 deep spatial `<think>`) into ms-swift JSONL."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Sequence

SERVICE_DIR = Path(__file__).resolve().parent.parent.parent
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from flywheel.benchmark.tiered_agent import (  # noqa: E402
    CARDINAL_VECTORS,
    PassiveWorldMemory,
    TIERED_SYSTEM_PROMPT,
    detect_tiered_escalation,
    parse_tiered_decision_output,
)
from flywheel.db import utc_now_iso  # noqa: E402

_THINK_RE = re.compile(r"<think>([\s\S]*?)</think>", re.I)
_BUDGET_CUTOFF_RE = re.compile(
    r"\s*I have thought about this long enough;\s*time to give my answer\.?\s*$",
    re.I,
)


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _extract_raw_think(raw_output: str) -> str:
    parts = [m.strip() for m in _THINK_RE.findall(str(raw_output or "")) if m.strip()]
    joined = "\n\n".join(parts).strip()
    return _BUDGET_CUTOFF_RE.sub("", joined).strip()


def _synthesize_spatial_diagnosis(proposal: dict[str, Any], clean_think: str) -> str:
    existing = str(proposal.get("spatial_diagnosis") or "").strip()
    if existing:
        return existing
    evidence = str(proposal.get("evidence") or "").strip()
    plan_text = str(proposal.get("plan") or "").strip()
    if evidence and plan_text:
        return f"{evidence}；纠偏策略：{plan_text}"[:220]
    first_line = next((ln.strip() for ln in clean_think.splitlines() if ln.strip()), "")
    return (evidence or plan_text or first_line)[:220]


def _format_user_prompt(
    *,
    goal: str,
    memory: PassiveWorldMemory,
    history: list[dict[str, Any]],
    escalation: tuple[str, str] | None,
    is_tier2: bool,
) -> str:
    recent_lines: list[str] = []
    for h in history[-6:]:
        diff_val = float(h.get("screen_diff", 0.0))
        blocked_flag = " [无位移/受阻]" if h.get("action") in CARDINAL_VECTORS and diff_val < 0.004 else ""
        recent_lines.append(
            f"Step {h['step_index']}: {h['action']} x{h.get('steps', 1)} "
            f"(tier={h['tier']}, diff={diff_val:.4f}{blocked_flag}, evidence={str(h.get('evidence', ''))[:45]})"
        )
    history_block = "\n".join(recent_lines) if recent_lines else "（尚无历史操作，这是第 1 步）"

    user_lines = [
        f"当前任务目标：{goal}",
        f"当前相对位置与被动地图记忆：{memory.summarize()}",
        f"最近步骤执行回执：\n{history_block}",
    ]
    if is_tier2:
        esc_kind, esc_msg = escalation or (
            "stall",
            "连续同类动作画面无变化，说明当前位置未对齐或被物体/对话框挡住，请先仔细核对主角像素与目标相对位置后再纠偏。",
        )
        user_lines.append(
            f"\n【Tier 2 异常升级警告 ({esc_kind})】\n{esc_msg}\n"
            "请先在 spatial_diagnosis 字段中明确写出：\n"
            "1) 红帽主角紧挨着面对的是什么对象（墙壁/P.C牌子/门框/柜台/NPC/草丛/精灵球/蓝色门洞）；\n"
            "2) 真正目标与主角之间的相对方位和格数；\n"
            "3) 上一步受阻或绕圈的具体原因，以及下一步必须转向哪个方向或按 a 交互。"
        )
    user_lines.append("\n请结合当前截图与上述状态，严格输出单个 JSON 对象。")
    return "<image>" + "\n".join(user_lines)


def _split_samples(
    samples: list[dict[str, Any]],
    *,
    val_ratio: float,
    min_val_if_ge2: int = 0,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not samples:
        return [], []
    if val_ratio <= 0.0 or len(samples) < 2:
        return list(samples), []

    scored: list[tuple[str, dict[str, Any]]] = []
    for idx, item in enumerate(samples):
        meta = item.get("sash_meta") or {}
        key = f"{seed}:{meta.get('run_id')}:{meta.get('scenario_id')}:{meta.get('step_index')}:{idx}"
        scored.append((hashlib.sha256(key.encode("utf-8")).hexdigest(), item))
    scored.sort(key=lambda pair: pair[0])

    val_count = round(len(samples) * float(val_ratio))
    val_count = max(min_val_if_ge2, val_count)
    val_count = min(val_count, len(samples) - 1)
    val_rows = [item for _, item in scored[:val_count]]
    train_rows = [item for _, item in scored[val_count:]]
    return train_rows, val_rows


def pack_tiered_runs_to_sft(
    *,
    run_dirs: Sequence[Path | str],
    out_dir: Path | str,
    include_statuses: Sequence[str] = ("achieved", "won"),
    include_tier2_from_all_scenarios: bool = True,
    min_tier2_think_chars: int = 120,
    upsample_tier2: int = 3,
    val_ratio: float = 0.15,
    history_window: int = 6,
    seed: int = 42,
) -> dict[str, Any]:
    """Convert `airi-tiered` benchmark traces into ms-swift SFT JSONLs (`train`/`val`)."""
    del history_window  # Kept for signature clarity; uses tiered_agent 6-step receipt window.
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    allowed_statuses = {str(s).strip().lower() for s in include_statuses}

    tier1_samples: list[dict[str, Any]] = []
    tier2_samples: list[dict[str, Any]] = []
    skipped_zero_think_tier2 = 0
    skipped_stalled_tier1 = 0
    source_runs: list[str] = []

    for raw_run in run_dirs:
        run_dir = Path(raw_run)
        summary_path = run_dir / "summary.json"
        if not summary_path.is_file():
            raise FileNotFoundError(f"Missing benchmark summary.json at {summary_path}")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        run_id = str(summary.get("run_id") or run_dir.name)
        source_runs.append(run_id)
        scenarios = summary.get("scenarios") or {}

        for sid, sc_data in scenarios.items():
            if not isinstance(sc_data, dict):
                continue
            steps_file = run_dir / str(sid) / "steps.jsonl"
            if not steps_file.is_file():
                continue
            goal = str(sc_data.get("goal") or "").strip() or str(sid)
            task_status = str((sc_data.get("metrics") or {}).get("task_status") or "").strip().lower()
            allow_tier1 = task_status in allowed_statuses

            memory = PassiveWorldMemory()
            history: list[dict[str, Any]] = []

            for line in steps_file.read_text(encoding="utf-8", errors="replace").splitlines():
                stripped = line.strip()
                if not stripped:
                    continue
                row = json.loads(stripped)
                tier = str(row.get("tier") or "")
                raw_output = str(row.get("raw_output") or "")
                step_index = int(row.get("step_index") or (len(history) + 1))
                diff_val = float(row.get("screen_diff") or 0.0)
                effective_change = bool(row.get("effective_change"))

                _, proposal, _, parse_err = parse_tiered_decision_output(raw_output)
                if proposal is None or parse_err is not None:
                    continue

                frame_rel_raw = str(row.get("frame_before") or "").replace("\\", "/").lstrip("/")
                src_frame = run_dir / frame_rel_raw
                if src_frame.is_file() and tier in ("tier1_direct", "tier2_escalated"):
                    if tier == "tier2_escalated" and (allow_tier1 or include_tier2_from_all_scenarios):
                        clean_think = _extract_raw_think(raw_output)
                        if len(clean_think) < int(min_tier2_think_chars):
                            skipped_zero_think_tier2 += 1
                        else:
                            escalation = detect_tiered_escalation(history, stall_threshold=2)
                            user_text = _format_user_prompt(
                                goal=goal,
                                memory=memory,
                                history=history,
                                escalation=escalation,
                                is_tier2=True,
                            )
                            diag_text = _synthesize_spatial_diagnosis(proposal, clean_think)
                            tier2_json = {
                                "spatial_diagnosis": diag_text,
                                "scene": proposal["scene"],
                                "goal_status": proposal["goal_status"],
                                "action": proposal["action"],
                                "steps": proposal["steps"],
                                "evidence": proposal["evidence"],
                                "plan": proposal["plan"],
                            }
                            assistant_reply = f"<think>{clean_think}</think>\n{json.dumps(tier2_json, ensure_ascii=False)}"
                            rel_img = f"images/tiered/{run_id}/{sid}/{src_frame.name}"
                            _link_or_copy(src_frame, out_dir / rel_img)
                            tier2_samples.append(
                                {
                                    "messages": [
                                        {"role": "system", "content": TIERED_SYSTEM_PROMPT},
                                        {"role": "user", "content": user_text},
                                        {"role": "assistant", "content": assistant_reply, "loss": True},
                                    ],
                                    "images": [rel_img],
                                    "sash_meta": {
                                        "stage": "tiered_sft",
                                        "tier": "tier2_escalated",
                                        "genre": "pokemon",
                                        "game_id": "pokemon_firered_tiered",
                                        "run_id": run_id,
                                        "scenario_id": str(sid),
                                        "task_status": task_status,
                                        "step_index": step_index,
                                        "think_chars": len(clean_think),
                                    },
                                }
                            )
                    elif tier == "tier1_direct" and allow_tier1:
                        is_stalled_move = (
                            proposal["action"] in CARDINAL_VECTORS
                            and not effective_change
                            and diff_val < 0.004
                        )
                        if is_stalled_move:
                            skipped_stalled_tier1 += 1
                        else:
                            user_text = _format_user_prompt(
                                goal=goal,
                                memory=memory,
                                history=history,
                                escalation=None,
                                is_tier2=False,
                            )
                            tier1_json = {
                                "scene": proposal["scene"],
                                "goal_status": proposal["goal_status"],
                                "action": proposal["action"],
                                "steps": proposal["steps"],
                                "evidence": proposal["evidence"],
                                "plan": proposal["plan"],
                            }
                            rel_img = f"images/tiered/{run_id}/{sid}/{src_frame.name}"
                            _link_or_copy(src_frame, out_dir / rel_img)
                            tier1_samples.append(
                                {
                                    "messages": [
                                        {"role": "system", "content": TIERED_SYSTEM_PROMPT},
                                        {"role": "user", "content": user_text},
                                        {
                                            "role": "assistant",
                                            "content": json.dumps(tier1_json, ensure_ascii=False),
                                            "loss": True,
                                        },
                                    ],
                                    "images": [rel_img],
                                    "sash_meta": {
                                        "stage": "tiered_sft",
                                        "tier": "tier1_direct",
                                        "genre": "pokemon",
                                        "game_id": "pokemon_firered_tiered",
                                        "run_id": run_id,
                                        "scenario_id": str(sid),
                                        "task_status": task_status,
                                        "step_index": step_index,
                                        "think_chars": 0,
                                    },
                                }
                            )

                if proposal["action"] in CARDINAL_VECTORS:
                    memory.record_move(
                        direction=proposal["action"],
                        steps=int(proposal["steps"]),
                        screen_diff=diff_val,
                        note=proposal["evidence"],
                    )
                history.append(
                    {
                        "step_index": step_index,
                        "tier": tier,
                        "action": proposal["action"],
                        "steps": int(proposal["steps"]),
                        "scene": proposal["scene"],
                        "goal_status": proposal["goal_status"],
                        "evidence": proposal["evidence"],
                        "plan": proposal["plan"],
                        "screen_diff": diff_val,
                        "effective_change": effective_change,
                    }
                )

    t1_train, t1_val = _split_samples(tier1_samples, val_ratio=val_ratio, min_val_if_ge2=0, seed=seed)
    t2_train, t2_val = _split_samples(tier2_samples, val_ratio=val_ratio, min_val_if_ge2=1, seed=seed + 1)

    train_rows = list(t1_train) + (list(t2_train) * max(1, int(upsample_tier2)))
    val_rows = list(t1_val) + list(t2_val)
    rng = random.Random(seed)
    rng.shuffle(train_rows)

    train_path = out_dir / "tiered_sft_train.jsonl"
    val_path = out_dir / "tiered_sft_val.jsonl"
    train_path.write_text(
        ("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n") if train_rows else "",
        encoding="utf-8",
    )
    val_path.write_text(
        ("\n".join(json.dumps(r, ensure_ascii=False) for r in val_rows) + "\n") if val_rows else "",
        encoding="utf-8",
    )

    manifest = {
        "exported_at": utc_now_iso(),
        "out_dir": str(out_dir),
        "source_runs": source_runs,
        "include_statuses": sorted(allowed_statuses),
        "min_tier2_think_chars": int(min_tier2_think_chars),
        "upsample_tier2": int(upsample_tier2),
        "counts": {
            "tier1_unique": len(tier1_samples),
            "tier2_unique": len(tier2_samples),
            "tier1_train": len(t1_train),
            "tier1_val": len(t1_val),
            "tier2_train_unique": len(t2_train),
            "tier2_train_upsampled": len(t2_train) * max(1, int(upsample_tier2)),
            "tier2_val": len(t2_val),
            "total_train": len(train_rows),
            "total_val": len(val_rows),
            "skipped_zero_think_tier2": skipped_zero_think_tier2,
            "skipped_stalled_tier1": skipped_stalled_tier1,
        },
        "train_jsonl": str(train_path),
        "val_jsonl": str(val_path),
    }
    (out_dir / "tiered_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Pack airi-tiered benchmark traces into ms-swift SFT JSONLs")
    p.add_argument("--run-dir", action="append", required=True, help="Benchmark run dir (repeatable)")
    p.add_argument("--out-dir", required=True, help="Target SASH/SFT directory")
    p.add_argument("--min-tier2-think-chars", type=int, default=120)
    p.add_argument("--upsample-tier2", type=int, default=3)
    p.add_argument("--val-ratio", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    manifest = pack_tiered_runs_to_sft(
        run_dirs=args.run_dir,
        out_dir=args.out_dir,
        min_tier2_think_chars=args.min_tier2_think_chars,
        upsample_tier2=args.upsample_tier2,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
