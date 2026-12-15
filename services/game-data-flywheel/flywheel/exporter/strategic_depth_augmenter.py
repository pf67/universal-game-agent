"""V4.6 Strategic Depth (Tier 2-Deep) & Active Narrative Retrieval (`memory.search_narrative`) Augmenter.

100% game-agnostic and config-driven module for:
1. Auditing existing `V4.5` (or any `v3.2`) atomic SFT/DPO datasets for category balance,
   `<think>` length distribution, and `memory.search_narrative` tool-call share.
2. Mining multi-step active narrative retrieval causal chains
   (`tool_call: memory.search_narrative` -> post-tool grounded `act`) + same-context
   "blind guess vs retrieve quote first" DPO pairs from verified long-horizon investigation,
   courtroom, RPG, and parser-IF trajectories (strict causal scratchpad isolation).
3. Mining concise structured deep-think (`200..600` chars: Cost/Resource Check -> Board/State
   Evaluation -> Action Verification) tactical SFT samples + same-context "disabled/blind-pass
   vs legal tactical play" DPO pairs from verified winning/progressing multi-candidate live runs
   and OCR-grounded Channel 3B v2 strategy/card video datasets.
4. Enforcing 100% `audit_atomic_sample_m2_6` hard-gate admission and content-addressed
   independent image copying.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

SERVICE_DIR = Path(__file__).resolve().parent.parent.parent
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from flywheel.exporter.atomic_sft_packer import (  # noqa: E402
    _build_raw_turn_user_prompt,
    _extract_forbidden_patterns,
    _extract_raw_turn_goal,
    _link_or_copy,
    _make_sample,
    _render_raw_elements_block_detailed,
    _resolve_raw_surface_mode,
    _resolve_step_screenshot,
    _sort_attempts_monotonic,
    advance_causal_scratchpad_strict,
    audit_atomic_sample_m2_6,
    build_atomic_system_prompt_v32,
    detect_reversible_ui_fidget_steps,
    evaluate_episode_outcome_gate,
    extract_declared_keys_from_prompt,
    extract_grounded_place_ids_from_prompt,
    extract_registered_macros_from_prompt,
    sanitize_memory_notes_transient_refs,
    validate_atomic_sft_reply,
)
from flywheel.exporter.meta_recovery_pipeline import (  # noqa: E402
    _is_turn_dispatched_and_allowed,
    find_mrs_directive_leaks,
    strip_meta_recovery_directives,
)

_THINK_BLOCK_RE = re.compile(r"<think>([\s\S]*?)</think>", re.I)
_TACTICAL_NUM_RE = re.compile(
    r"(?:\d+\s*/\s*\d+|◈\s*\d+|⚔\s*\d+|⚑\s*\d+|\b(?:cost|mana|dp|hp|atk|def|score|turn|round|phase|vp)\b|费用|费|点数|血量|攻击|防御|阻挡|部署|回合|分数|分|门槛|阈值)",
    re.I,
)
_CJK_OR_WORD_RE = re.compile(r"[\u4e00-\u9fff]{2,8}|[A-Za-z][A-Za-z0-9_-]{3,20}")
_GENERIC_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "this",
        "that",
        "from",
        "into",
        "have",
        "will",
        "step",
        "mode",
        "click",
        "press",
        "wait",
        "action",
        "goal",
        "memory",
        "general",
        "episode",
        "in_progress",
        "continue",
        "current",
        "button",
        "option",
        "options",
        "select",
        "check",
        "verify",
        "facts",
        "fact",
        "tracked",
        "rules",
        "rule",
        "learned",
        "notes",
        "note",
        "screen",
        "evidence",
        "inventory",
        "phase",
        "state",
        "turn",
        "record",
        "records",
        "item",
        "items",
        "detail",
        "details",
        "dialog",
        "dialogue",
        "menu",
        "scene",
        "object",
        "player",
        "opponent",
        "game",
        "status",
        "summary",
        "archive",
        "query",
        "search",
        "confirm",
        "choose",
        "choice",
        "answer",
        "question",
        "present",
        "submit",
        "witness",
        "testimony",
        "clue",
        "clues",
        "profile",
        "profiles",
        "review",
        "reviewing",
        "inspect",
        "inspecting",
        "check",
        "checking",
        "physical",
        "available",
        "visible",
        "clicking",
        "clicked",
        "before",
        "after",
        "about",
        "which",
        "where",
        "there",
        "their",
        "would",
        "should",
        "could",
        "点击",
        "确认",
        "继续",
        "选择",
        "查看",
        "详情",
        "关闭",
        "取消",
        "进行",
        "当前",
        "下一步",
        "然后",
        "已经",
        "可以",
        "需要",
        "这个",
        "那个",
        "我们",
        "他们",
        "自己",
        "因为",
        "所以",
        "如果",
        "但是",
        "一个",
        "什么",
        "没有",
        "不是",
        "就是",
        "证物",
        "物证",
        "人证",
        "界面",
        "按钮",
        "对话",
        "问题",
        "答案",
        "记录",
        "菜单",
        "画面",
        "场景",
        "选项",
        "信息",
        "内容",
        "出示",
        "返回",
        "上一页",
        "下一页",
        "本案",
        "死者",
        "被告",
        "原告",
        "证言",
        "线索",
        "矛盾",
    }
)
_WM_HEADER_LINE_RE = re.compile(
    r"^\s*(?:Tracked Memory Facts|Learned Rules|Learned Workflow Macros|Recent Actions|\[Episodic Beats\]|\[Entities\]|\[Lead Ledger\]|\[Saved Checkpoints\]|\[Registered Macros\]|Memory ledger is currently empty)",
    re.I,
)


@dataclass
class StrategicDepthConfig:
    """Config-driven, game-agnostic parameters for V4.6 strategic depth & narrative retrieval mining."""

    deep_think_min_chars: int = 200
    deep_think_max_chars: int = 600
    min_enabled_candidates_for_tactical: int = 2
    min_memory_chars_for_narrative_dpo: int = 120
    max_tactical_sft_per_run: int = 180
    max_tactical_dpo_per_run: int = 100
    max_narrative_chain_sft_per_run: int = 200
    max_narrative_dpo_per_run: int = 120
    max_dataset_tactical_sft: int = 220
    max_dataset_tactical_dpo: int = 110
    strict_outcome_gate: bool = True
    dataset_tactical_sources: tuple[str, ...] = ("walkthrough_video_v2",)
    pass_action_tokens: tuple[str, ...] = (
        "pass",
        "skip",
        "end turn",
        "wait",
        "让过",
        "跳过",
        "不连锁",
        "结束回合",
        "这回合不打了",
        "空过",
    )
    chrome_exclude_tokens: tuple[str, ...] = (
        "settings",
        "sound",
        "volume",
        "music",
        "audio",
        "lobby",
        "matchmaking",
        "guide",
        "manual",
        "help",
        "save/load",
        "声音",
        "音效",
        "返回大厅",
        "新建牌桌",
        "上手指南",
        "会话与存档",
        "规则说明",
        "操作说明",
        "盯着点",
        "点此取消",
        "取消选目标",
    )
    narrative_scene_cues: tuple[str, ...] = (
        "?",
        "？",
        "evidence",
        "testimony",
        "clue",
        "witness",
        "contradict",
        "present",
        "record",
        "examine",
        "inventory",
        "puzzle",
        "证物",
        "物证",
        "人证",
        "出示",
        "矛盾",
        "证言",
        "线索",
        "质疑",
        "询问",
        "真相",
        "推理",
        "案发",
    )
    narrative_present_action_tokens: tuple[str, ...] = (
        "present",
        "submit",
        "objection",
        "accuse",
        "出示",
        "指证",
        "举证",
        "异议",
        "提交",
    )
    extra_config: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "StrategicDepthConfig":
        if not isinstance(raw, dict):
            return cls()
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        kwargs: dict[str, Any] = {}
        extra: dict[str, Any] = {}
        for k, v in raw.items():
            if k in known and k != "extra_config":
                if isinstance(getattr(cls, k, None), tuple) and isinstance(v, list):
                    kwargs[k] = tuple(str(x) for x in v)
                else:
                    kwargs[k] = v
            else:
                extra[k] = v
        if extra:
            kwargs["extra_config"] = extra
        return cls(**kwargs)


def _percentile(sorted_vals: Sequence[int | float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round((len(sorted_vals) - 1) * q))))
    return float(sorted_vals[idx])


def _summarize_lengths(values: Sequence[int]) -> dict[str, Any]:
    if not values:
        return {
            "count": 0,
            "mean": 0.0,
            "min": 0,
            "p25": 0.0,
            "p50": 0.0,
            "p75": 0.0,
            "p90": 0.0,
            "max": 0,
            "pct_under_200": 0.0,
            "pct_in_200_600": 0.0,
            "pct_over_600": 0.0,
        }
    sv = sorted(int(x) for x in values)
    n = len(sv)
    return {
        "count": n,
        "mean": round(sum(sv) / n, 2),
        "min": sv[0],
        "p25": round(_percentile(sv, 0.25), 1),
        "p50": round(_percentile(sv, 0.50), 1),
        "p75": round(_percentile(sv, 0.75), 1),
        "p90": round(_percentile(sv, 0.90), 1),
        "max": sv[-1],
        "pct_under_200": round(sum(1 for x in sv if x < 200) / n * 100.0, 2),
        "pct_in_200_600": round(sum(1 for x in sv if 200 <= x <= 600) / n * 100.0, 2),
        "pct_over_600": round(sum(1 for x in sv if x > 600) / n * 100.0, 2),
    }


def _extract_think_and_json(reply_text: str) -> tuple[str, dict[str, Any] | None]:
    raw = str(reply_text or "").strip()
    m = _THINK_BLOCK_RE.search(raw)
    think = m.group(1).strip() if m else ""
    body = _THINK_BLOCK_RE.sub("", raw).strip()
    if not (body.startswith("{") and body.endswith("}")):
        return think, None
    try:
        parsed = json.loads(body)
        return think, parsed if isinstance(parsed, dict) else None
    except ValueError:
        return think, None


def _clean_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _truncate_at_boundary(text: str, max_chars: int) -> str:
    cleaned = _clean_whitespace(text)
    if len(cleaned) <= max_chars:
        return cleaned
    if max_chars <= 8:
        return cleaned[:max_chars]
    cut = cleaned[: max_chars - 1]
    for sep in ("。", "；", ". ", "; ", "，", ", "):
        pos = cut.rfind(sep)
        if pos >= int(max_chars * 0.50):
            return cut[: pos + (1 if sep in ("。", "；", "，") else 0)].rstrip()
    pos_sp = cut.rfind(" ")
    if pos_sp >= int(max_chars * 0.35):
        return cut[:pos_sp].rstrip() + "…"
    return cut.rstrip() + "…"


def _is_chrome_name(name: str, cfg: StrategicDepthConfig) -> bool:
    low = str(name or "").strip().lower()
    if not low:
        return True
    return any(tok.lower() in low for tok in cfg.chrome_exclude_tokens)


def _is_pass_name(name: str, cfg: StrategicDepthConfig) -> bool:
    low = str(name or "").strip().lower()
    if not low:
        return False
    return any(tok.lower() in low for tok in cfg.pass_action_tokens)


def _format_action_brief(action: dict[str, Any], elem_map: dict[str, str] | None = None) -> str:
    op = str(action.get("op") or "").strip().lower()
    if op == "click":
        if action.get("ref"):
            ref = str(action["ref"])
            lbl = (elem_map or {}).get(ref, "")
            return f"click {ref} ({_truncate_at_boundary(lbl, 42)})" if lbl else f"click {ref}"
        return f"click ({action.get('x')}, {action.get('y')})"
    if op == "drag":
        if action.get("fromRef") or action.get("toRef"):
            return f"drag {action.get('fromRef')} -> {action.get('toRef')}"
        return f"drag ({action.get('fromX')},{action.get('fromY')}) -> ({action.get('toX')},{action.get('toY')})"
    if op == "type":
        txt = _truncate_at_boundary(str(action.get("text") or ""), 40)
        return f'type "{txt}"'
    if op == "press_key":
        rep = action.get("repeat")
        return f"press_key {action.get('key')}" + (f" x{rep}" if rep and int(rep) > 1 else "")
    if op == "wait":
        return f"wait {action.get('ms', 1000)}ms"
    return f"{op} {json.dumps(action, ensure_ascii=False)[:60]}"


def _extract_sentences(text: str) -> list[str]:
    clean = re.sub(r"\*\*([^*]+)\*\*", r"\1", str(text or ""))
    clean = re.sub(r"(?m)^\s*#+\s*", "", clean)
    clean = re.sub(r"\r\n?", "\n", clean)
    parts: list[str] = []
    for para in clean.split("\n"):
        para = para.strip().lstrip("-*•0123456789.) ").strip()
        if not para:
            continue
        for seg in re.split(r"(?<=[。！？.!?])\s+", para):
            s = _clean_whitespace(seg)
            if len(s) >= 8:
                parts.append(s)
    return parts


# Shared `<think>` section heading skeletons used IDENTICALLY by both DPO `chosen` and `rejected` (`P1-2` anti-reward-hacking!)
_NARRATIVE_TOOL_THINK_LABELS = (
    "1) Scene & Evidence Check: ",
    "2) Memory & Candidate Check: ",
    "3) Decision & Verification: ",
)
_NARRATIVE_POST_THINK_LABELS = (
    "1) Retrieved Record Verification: ",
    "2) Candidate & Contradiction Match: ",
    "3) Verified Action: ",
)
_TACTICAL_THINK_LABELS = (
    "1) Cost & Legality Check: ",
    "2) Board & Threshold Evaluation: ",
    "3) Action Verification: ",
)


def format_structured_deep_think(
    *,
    raw_thought: str,
    rationale: str,
    action_brief: str,
    mode: str = "tactical",
    obs_summary: str = "",
    memory_summary: str = "",
    candidate_summary: str = "",
    cfg: StrategicDepthConfig | None = None,
) -> str:
    """Format grounded concise deep-think strictly within `[min_chars, max_chars]` (default `200..600`).

    Zero hallucination: draws strictly from provided teacher thought, rationale, visible observation,
    memory excerpt, and candidate list.
    """
    c = cfg or StrategicDepthConfig()
    min_c = max(120, int(c.deep_think_min_chars))
    max_c = max(min_c + 40, int(c.deep_think_max_chars))
    sentences = _extract_sentences(raw_thought)

    cost_cues = ("cost", "mana", "dp", "hp", "atk", "def", "resource", "disabled", "afford", "费", "部署", "阻挡", "血", "攻", "防", "禁用", "可用", "阈值", "◈", "⚔", "⚑", "/")
    board_cues = ("board", "region", "lane", "enemy", "opponent", "threat", "advantage", "compare", "threshold", "win", "score", "地区", "场面", "对手", "敌", "优势", "比较", "候选", "比分", "回合", "防线", "冲刺", "夺权")
    narr_cues = ("testimony", "evidence", "clue", "archive", "search", "contradict", "witness", "quote", "verify", "location", "time", "证物", "证言", "线索", "矛盾", "检索", "原话", "核实", "时间", "地点", "人物", "档案")

    def _pick(cues: tuple[str, ...], used: set[int]) -> str:
        for i, s in enumerate(sentences):
            if i in used:
                continue
            low = s.lower()
            if any(k in low for k in cues):
                used.add(i)
                return s
        for i, s in enumerate(sentences):
            if i not in used:
                used.add(i)
                return s
        return ""

    used_idx: set[int] = set()
    if mode == "narrative_tool":
        b1_src = _pick(narr_cues, used_idx) or obs_summary or rationale
        b2_src = _pick(narr_cues + board_cues, used_idx) or memory_summary or candidate_summary or rationale
        b3_src = rationale or f"Execute {action_brief} before committing a direct answer."
        labels = _NARRATIVE_TOOL_THINK_LABELS
    elif mode == "narrative_post_tool":
        b1_src = _pick(narr_cues, used_idx) or memory_summary or obs_summary
        b2_src = _pick(board_cues + narr_cues, used_idx) or candidate_summary or rationale
        b3_src = rationale or f"Commit verified action {action_brief} grounded in retrieved record."
        labels = _NARRATIVE_POST_THINK_LABELS
    else:
        b1_src = _pick(cost_cues, used_idx) or candidate_summary or obs_summary
        b2_src = _pick(board_cues, used_idx) or memory_summary or obs_summary
        b3_src = rationale or f"Execute {action_brief} for verified board advantage."
        labels = _TACTICAL_THINK_LABELS

    # Enrich concisely from grounded sources only if total would fall below `min_c`
    b1 = _truncate_at_boundary(b1_src or obs_summary or "Inspect current legal options and active state.", 185)
    b2 = _truncate_at_boundary(b2_src or candidate_summary or memory_summary or "Compare candidate outcomes against current objective thresholds.", 185)
    b3_base = _clean_whitespace(f"{action_brief} — {b3_src}" if action_brief and action_brief not in b3_src else b3_src)
    b3 = _truncate_at_boundary(b3_base, 175)

    def _assemble(x1: str, x2: str, x3: str) -> str:
        return f"{labels[0]}{x1}\n{labels[1]}{x2}\n{labels[2]}{x3}"

    text = _assemble(b1, b2, b3)

    # If shorter than `min_c`, append remaining grounded context (unused sentences / obs / candidates / memory)
    extra_pool = [
        *[s for i, s in enumerate(sentences) if i not in used_idx],
        obs_summary,
        candidate_summary,
        memory_summary,
        rationale,
    ]
    for extra in extra_pool:
        if len(text) >= min_c:
            break
        ext = _clean_whitespace(extra)
        if not ext or ext in text:
            continue
        room = max_c - len(text) - 2
        if room < 24:
            break
        snippet = _truncate_at_boundary(ext, min(room, 160))
        if snippet and snippet not in text:
            if len(b2) <= len(b1):
                b2 = _clean_whitespace(f"{b2} {snippet}")
            else:
                b1 = _clean_whitespace(f"{b1} {snippet}")
            text = _assemble(b1, b2, b3)

    # Final safety guard if source turn had minimal text
    if len(text) < min_c:
        pad_note = (
            f"Verify exact target legality ({action_brief}) against current visible state before committing to avoid wasted or illegal moves."
            if mode != "narrative_tool"
            else f"Confirm exact archived wording via {action_brief} before choosing among competing options."
        )
        b3 = _clean_whitespace(f"{b3} {pad_note}")
        text = _assemble(b1, b2, b3)

    # Hard cap `<= max_c` while preserving all 3 structured bullets cleanly
    if len(text) > max_c:
        overhead = sum(len(lb) for lb in labels) + 2
        budget = max(90, max_c - overhead)
        w1 = max(30, int(budget * 0.34))
        w2 = max(30, int(budget * 0.34))
        w3 = max(30, budget - w1 - w2)
        text = _assemble(
            _truncate_at_boundary(b1, w1),
            _truncate_at_boundary(b2, w2),
            _truncate_at_boundary(b3, w3),
        )
        if len(text) > max_c:
            text = _truncate_at_boundary(text, max_c)

    return text


def audit_v45_dataset_balance(
    sft_jsonl_paths: Sequence[Path | str],
    dpo_jsonl_paths: Sequence[Path | str] = (),
) -> dict[str, Any]:
    """Audit existing `V4.5` (or any `v3.2`) SFT & DPO JSONL datasets for category, `<think>`, and tool balance."""
    total_sft = 0
    by_category: Counter[str] = Counter()
    by_tier: Counter[str] = Counter()
    by_surface: Counter[str] = Counter()
    by_mode: Counter[str] = Counter()
    by_source: Counter[str] = Counter()
    by_game: Counter[str] = Counter()
    by_tool_cap: Counter[str] = Counter()

    all_think_lens: list[int] = []
    tier2_think_lens: list[int] = []
    think_by_category: dict[str, list[int]] = {}
    think_by_game: dict[str, list[int]] = {}
    files_scanned: list[str] = []

    for raw_p in sft_jsonl_paths:
        p = Path(raw_p)
        if not p.is_file():
            continue
        files_scanned.append(str(p))
        with p.open("r", encoding="utf-8", errors="replace") as fh:
            for ln in fh:
                if not ln.strip():
                    continue
                row = json.loads(ln)
                total_sft += 1
                meta = row.get("sash_meta") or {}
                cat = str(meta.get("category") or "unknown").strip() or "unknown"
                tier = str(meta.get("tier") or "unknown").strip() or "unknown"
                surf = str(meta.get("surface") or "unknown").strip() or "unknown"
                src = str(meta.get("v4_5_source") or meta.get("source") or "unknown").strip() or "unknown"
                gid = str(meta.get("game_id") or meta.get("game") or "unknown").strip() or "unknown"
                by_category[cat] += 1
                by_tier[tier] += 1
                by_surface[surf] += 1
                by_source[src] += 1
                by_game[gid] += 1

                msgs = row.get("messages") or []
                ast = str(msgs[2].get("content") or "") if len(msgs) >= 3 else ""
                think, rec = _extract_think_and_json(ast)
                th_len = len(think)
                if th_len > 0:
                    all_think_lens.append(th_len)
                if "tier2" in tier.lower() or th_len > 0:
                    tier2_think_lens.append(th_len)
                    think_by_category.setdefault(cat, []).append(th_len)
                    think_by_game.setdefault(gid, []).append(th_len)
                if isinstance(rec, dict):
                    m = str(rec.get("mode") or "unknown")
                    by_mode[m] += 1
                    if m == "tool_call":
                        cap = str(rec.get("capability") or "unknown")
                        by_tool_cap[cap] += 1
                else:
                    by_mode["parse_error"] += 1

    total_dpo = 0
    dpo_by_subkind: Counter[str] = Counter()
    dpo_narrative_retrieval = 0
    dpo_tactical = 0
    dpo_files_scanned: list[str] = []
    for raw_p in dpo_jsonl_paths:
        p = Path(raw_p)
        if not p.is_file():
            continue
        dpo_files_scanned.append(str(p))
        with p.open("r", encoding="utf-8", errors="replace") as fh:
            for ln in fh:
                if not ln.strip():
                    continue
                row = json.loads(ln)
                total_dpo += 1
                meta = row.get("dpo_meta") or {}
                sk = str(meta.get("subkind") or meta.get("category") or "unknown")
                dpo_by_subkind[sk] += 1
                msgs = row.get("messages") or []
                ast = str(msgs[2].get("content") or "") if len(msgs) >= 3 else ""
                _, rec = _extract_think_and_json(ast)
                if isinstance(rec, dict) and rec.get("mode") == "tool_call" and rec.get("capability") == "memory.search_narrative":
                    dpo_narrative_retrieval += 1
                if "tactical" in sk.lower() or "outcome" in sk.lower() or "card" in sk.lower():
                    dpo_tactical += 1

    sn_cnt = int(by_tool_cap.get("memory.search_narrative", 0))
    sn_pct = round((sn_cnt / total_sft) * 100.0, 4) if total_sft else 0.0

    # Diagnose objective coverage gaps
    diagnosed_gaps: list[str] = []
    if total_sft > 0 and sn_pct < 2.0:
        diagnosed_gaps.append(
            f"low_search_narrative_share:{sn_cnt}/{total_sft} ({sn_pct:.2f}% < 2.0%)"
        )
    if dpo_narrative_retrieval == 0:
        diagnosed_gaps.append("zero_narrative_retrieval_dpo_pairs")
    tier2_summary = _summarize_lengths(tier2_think_lens)
    if tier2_summary["count"] > 0 and tier2_summary["pct_under_200"] > 20.0:
        diagnosed_gaps.append(f"shallow_tier2_think_share:{tier2_summary['pct_under_200']:.1f}%_under_200_chars")

    return {
        "schemaVersion": "v4_6_dataset_balance_audit.v1",
        "sft_files_scanned": files_scanned,
        "dpo_files_scanned": dpo_files_scanned,
        "total_sft": total_sft,
        "total_dpo": total_dpo,
        "by_category": dict(by_category.most_common()),
        "by_tier": dict(by_tier.most_common()),
        "by_surface": dict(by_surface.most_common()),
        "by_mode": dict(by_mode.most_common()),
        "by_source": dict(by_source.most_common(30)),
        "by_game": dict(by_game.most_common(30)),
        "tool_call_capabilities": dict(by_tool_cap.most_common()),
        "memory_search_narrative": {
            "count": sn_cnt,
            "share_pct": sn_pct,
            "dpo_pairs": dpo_narrative_retrieval,
        },
        "think_chars": {
            "non_empty_think": _summarize_lengths(all_think_lens),
            "tier2_all": tier2_summary,
            "by_category": {k: _summarize_lengths(v) for k, v in sorted(think_by_category.items())},
            "by_game_top15": {
                k: _summarize_lengths(think_by_game[k])
                for k, _ in by_game.most_common(15)
                if k in think_by_game
            },
        },
        "dpo": {
            "total": total_dpo,
            "by_subkind": dict(dpo_by_subkind.most_common()),
            "narrative_retrieval_dpo": dpo_narrative_retrieval,
            "tactical_dpo": dpo_tactical,
        },
        "diagnosed_gaps": diagnosed_gaps,
    }


def _copy_verified_image(src: Path, out_dir: Path, rel_subdir: str) -> str | None:
    if not src.is_file():
        return None
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    rel = f"images/v4_6_strategic/{rel_subdir}/{digest[:24]}_{src.name}"
    dst = out_dir / rel
    _link_or_copy(src, dst)
    if dst.is_symlink() or not dst.is_file():
        return None
    if hashlib.sha256(dst.read_bytes()).hexdigest() != digest:
        return None
    return rel


_CJK_CLAUSE_SPLIT_RE = re.compile(
    r"[\s，。！？；：、（）()《》「」『』“”\"'—\-·/|,:;!?]+|[的了在是与和但而并以被将把对从于为及有就还很也都这那个某其所]"
)


def _extract_grounded_query_term(
    *,
    working_memory: str,
    rationale: str = "",
    thought: str = "",
    chosen_label: str = "",
    visible_text: str = "",
    visible_option_labels: Sequence[str] = (),
    pre_decision_only: bool = False,
) -> str | None:
    """Derive a deterministic, crisp entity/clue narrative search query present in `working_memory` fact bodies.

    When `pre_decision_only=True` (`P1-1`), strictly forbids peeking at `chosen_label`, `rationale`, or `thought`
    and derives the query ONLY from pre-decision visible text, visible competing options, and pre-turn memory facts!
    """
    wm = str(working_memory or "")
    if not wm.strip():
        return None

    # Extract only fact-body prose & structured title headers (never boilerplate headers or snake_case keys)
    fact_bodies: list[str] = []
    fact_titles: list[str] = []
    for ln in wm.splitlines():
        s = ln.strip()
        if not s or _WM_HEADER_LINE_RE.match(s):
            continue
        if s.startswith("- "):
            _, sep, rhs = s[2:].partition(":")
            body = rhs.strip() if sep else s[2:].strip()
        else:
            body = s
        if body:
            fact_bodies.append(body)
            # Capture crisp head phrase before `：`, `——`, or `（` (e.g. `证物：小区登记表——...` -> `小区登记表`)
            head = re.split(r"[——（(，。]", body, maxsplit=1)[0]
            if "：" in head:
                head = head.split("：", 1)[1]
            elif ":" in head:
                head = head.split(":", 1)[1]
            head = head.strip(" -—·\"'“”《》「」")
            if 2 <= len(head) <= 12 and head.lower() not in _GENERIC_STOPWORDS:
                fact_titles.append(head)
    if not fact_bodies:
        return None
    wm_body_text = "\n".join(fact_bodies)
    wm_body_low = wm_body_text.lower()

    def _is_good_query_token(tok: str) -> bool:
        t = tok.strip()
        low = t.lower()
        if not t or low in _GENERIC_STOPWORDS or "_" in t:
            return False
        if t.isascii():
            return 4 <= len(t) <= 20 and not t.isdigit()
        return 2 <= len(t) <= 8

    def _extract_phrases(text: str) -> list[str]:
        out: list[str] = []
        for seg in _CJK_CLAUSE_SPLIT_RE.split(str(text or "")):
            s = seg.strip()
            if not s:
                continue
            if _is_good_query_token(s):
                out.append(s)
            elif not s.isascii() and len(s) > 8:
                continue
            else:
                for m in re.findall(r"[A-Za-z][A-Za-z0-9-]{3,19}", s):
                    if _is_good_query_token(m):
                        out.append(m)
        return list(dict.fromkeys(out))

    visible_opts_joined = " ".join(str(x or "").strip() for x in visible_option_labels if str(x or "").strip())
    sources = (
        (visible_text, visible_opts_joined)
        if pre_decision_only
        else (chosen_label, visible_text, visible_opts_joined, rationale, thought)
    )

    # 1) Best: exact grounded fact title appearing in visible context (and options)
    ctx_combined_low = " ".join(s for s in sources if s).lower()
    for title in sorted(dict.fromkeys(fact_titles), key=lambda x: (-len(x), x)):
        if title.lower() in ctx_combined_low:
            return title

    # 2) Crisp clause/entity overlap between visible context and working-memory fact bodies
    for src in sources:
        if not src:
            continue
        phrases = _extract_phrases(src)
        for tok in sorted(phrases, key=lambda x: (0 if not x.isascii() else 1, -len(x), x)):
            if tok.lower() in wm_body_low:
                return tok

    if pre_decision_only:
        # In strict pre-decision mode, require genuine overlap between visible scene/options and memory!
        return None

    # 3) Fallback: latest crisp fact title in working memory
    if fact_titles:
        return fact_titles[0]

    # 4) Last fallback: crisp phrase from the latest working-memory fact body
    for body in fact_bodies:
        phrases = _extract_phrases(body)
        if phrases:
            return max(phrases, key=lambda x: (1 if not x.isascii() else 0, len(x)))
    return None


def format_realistic_rejected_think(
    *,
    rejected_kind: str,
    target_label: str,
    action_brief: str,
    obs_summary: str = "",
    candidate_summary: str = "",
    cfg: StrategicDepthConfig | None = None,
) -> tuple[str, str]:
    """Generate format-matched, natural, non-giveaway `<think>` & `rationale` for Tier-2 DPO negatives (`P1-2`).

    Strictly mirrors `chosen`'s 3-bullet `<think>...</think>` structure (`1) ... 2) ... 3) ...`) and natural
    first-person gameplay tone (hasty recollection, rushing a visible card, or over-conservative resource holding)
    with ZERO self-incriminating phrasing (`blindly`, `guessing`, `without checking`, `unaffordable`, `盲猜`, etc.).
    Returns `(think_text, natural_rationale)`.
    """
    c = cfg or StrategicDepthConfig()
    min_c = max(120, int(c.deep_think_min_chars))
    max_c = max(min_c + 40, min(500, int(c.deep_think_max_chars)))
    obs_snip = _truncate_at_boundary(obs_summary or "Current interactive screen is active with visible options.", 120)
    cand_snip = _truncate_at_boundary(candidate_summary or f"Visible option: {target_label or action_brief}.", 120)
    lbl = _truncate_at_boundary(target_label or action_brief, 48)

    if rejected_kind == "narrative_skip_retrieval":
        l1, l2, l3 = _NARRATIVE_TOOL_THINK_LABELS
        b1 = f"{l1}{obs_snip}"
        b2 = f"{l2}Based on my quick recollection of earlier dialogue and visible entries ({cand_snip}), '{lbl}' looks like the most direct match to advance immediately."
        b3 = f"{l3}{action_brief} — Proceed directly with '{lbl}' to keep momentum instead of spending an extra turn on archive lookup."
        rat = f"Select '{lbl}' directly based on quick recollection of earlier dialogue."
    elif rejected_kind == "blind_click_disabled":
        l1, l2, l3 = _TACTICAL_THINK_LABELS
        b1 = f"{l1}{obs_snip}"
        b2 = f"{l2}'{lbl}' stands out in the visible controls ({cand_snip}) and looks strong for contesting the current board threshold right away."
        b3 = f"{l3}{action_brief} — Attempt to activate '{lbl}' immediately to build board pressure this turn."
        rat = f"Activate '{lbl}' directly to press board advantage this turn."
    elif rejected_kind == "premature_empty_pass":
        l1, l2, l3 = _TACTICAL_THINK_LABELS
        b1 = f"{l1}{obs_snip}"
        b2 = f"{l2}Current state ({cand_snip}) seems manageable, so conserving hand cards and remaining energy for the following round looks safer."
        b3 = f"{l3}{action_brief} — Choose '{lbl}' to hold current resources and observe the next state transition."
        rat = f"Choose '{lbl}' to conserve remaining cards and resources for the next round."
    else:
        l1, l2, l3 = _TACTICAL_THINK_LABELS
        b1 = f"{l1}{obs_snip}"
        b2 = f"{l2}{cand_snip} — Holding briefly lets animations and incoming opponent movements settle before committing an action."
        b3 = f"{l3}{action_brief} — Pause briefly so the board layout stabilizes before making the next move."
        rat = "Wait briefly for the current state and animations to settle before committing."

    # P1-2: Final giveaway/self-disclosure sanitization over dynamically interpolated template text,
    # budgeting EACH bullet independently so all 3 shared headings (`1)`, `2)`, `3)`) ALWAYS remain intact!
    _gw_scrub = re.compile(
        r"\b(?:blindly|guessing|without\s+checking|without\s+verifying|unaffordable)\b|盲猜|盲目",
        re.I,
    )
    per_b_max = max(64, (max_c - 6) // 3)
    bullets = [
        _truncate_at_boundary(re.sub(r"[ \t]{2,}", " ", _gw_scrub.sub("quickly", b)).strip(), per_b_max)
        for b in (b1, b2, b3)
    ]
    text = "\n".join(bullets)
    rat = re.sub(r"[ \t]{2,}", " ", _gw_scrub.sub("quickly", rat)).strip()
    return text, rat


def _receipt_has_verified_hits(receipt_line: str) -> bool:
    """Return True ONLY when a `memory.search_narrative` tool receipt confirms concrete grounded hits (`P1-3`).

    NEVER treats bare receipt length OR false/zero boolean flags (`confirmed: false`, `hit: false`, `count: 0`) as a hit!
    """
    raw = str(receipt_line or "").strip()
    if not raw:
        return False
    low = raw.lower()
    if any(
        err in low
        for err in (
            "error",
            "failed",
            "not found",
            "none found",
            "nothing found",
            "no matches",
            "no hits",
            "no results",
            "0 hits",
            "0 matches",
            "0 results",
            "zero hits",
            "zero results",
            "empty",
            "未找到",
            "无结果",
            "无匹配",
            "没有匹配",
            "无命中",
            "查无",
            '"hits":[]',
            '"hits": []',
            '"matches":[]',
            '"matches": []',
            '"results":[]',
            '"results": []',
            '"records":[]',
            '"records": []',
            '"totalhits":0',
            '"totalhits": 0',
        )
    ):
        return False
    # Explicitly reject negative boolean/zero status expressions (`confirmed: false`, `hit=false`, `count: 0`, `total: 0`)!
    if re.search(r"""["']?(?:confirmed|found|hit|matched|success)["']?\s*[:=]\s*(?:false|0|no|null|none)\b""", low):
        return False
    if re.search(r"""["']?(?:hits|matches|results|records|count|total|hitcount|totalhits|matchcount)["']?\s*[:=]\s*0\b""", low):
        return False

    j_idx = raw.find("{")
    if j_idx >= 0:
        try:
            obj = json.loads(raw[j_idx:])
            if isinstance(obj, dict):
                for bool_k in ("confirmed", "found", "matched", "hit", "success"):
                    if bool_k in obj and obj[bool_k] is False:
                        return False
                for list_k in ("hits", "matches", "results", "records"):
                    if list_k in obj:
                        return isinstance(obj[list_k], list) and len(obj[list_k]) > 0
                for cnt_k in ("hitCount", "totalHits", "matchCount", "count", "total"):
                    if cnt_k in obj and isinstance(obj[cnt_k], (int, float)) and not isinstance(obj[cnt_k], bool):
                        return float(obj[cnt_k]) > 0
                if any(obj.get(bool_k) is True for bool_k in ("confirmed", "found", "matched")):
                    return True
                return False
        except ValueError:
            pass
    # Require explicit positive hit count (`N hits/matches/results`, N >= 1) OR grounded step citation `[sN]` after `=>` with substantive non-zero-hit text OR explicit `confirmed: true`!
    if re.search(r"(?<![0-9])[1-9]\d*\s*(?:hits?|matches?|results?|条命中|条记录)", low):
        return True
    if re.search(r"(?:\[\s*s\d+\s*\]|\bstep\s*#?\s*\d+\b)", low) and "=>" in raw:
        payload_after = raw.split("=>", 1)[1].strip()
        payload_body = re.sub(r"(?:\[\s*s\d+\s*\]|\bstep\s*#?\s*\d+\b)", "", payload_after, flags=re.I).strip(" :-—|")
        if len(payload_body) >= 12:
            return True
    if re.search(r"\bconfirmed\s*[:=]\s*true\b", low):
        return True
    return False


def _turn_has_verified_immediate_progress(turn: dict[str, Any]) -> bool:
    """Check whether a dispatched turn achieved concrete causal progress beyond bare `uiChanged` (`P1-3`)."""
    if turn.get("canonicalProgress") is True:
        return True
    ev_b = turn.get("evalBefore") if isinstance(turn.get("evalBefore"), dict) else {}
    ev_a = turn.get("evalAfter") if isinstance(turn.get("evalAfter"), dict) else {}
    sb = ev_b.get("objectiveScore") if ev_b.get("objectiveScore") is not None else ev_b.get("score")
    sa = ev_a.get("objectiveScore") if ev_a.get("objectiveScore") is not None else ev_a.get("score")
    if isinstance(sb, (int, float)) and isinstance(sa, (int, float)) and sa > sb:
        return True
    mb = ev_b.get("milestonesCompleted")
    ma = ev_a.get("milestonesCompleted")
    if isinstance(mb, (int, float)) and isinstance(ma, (int, float)) and ma > mb:
        return True
    cb = ev_b.get("chapterIndex")
    ca = ev_a.get("chapterIndex")
    if isinstance(cb, (int, float)) and isinstance(ca, (int, float)) and ca > cb:
        return True
    if ev_a.get("isTerminal") is True and str(ev_a.get("terminalOutcome") or "").strip().lower() in ("win", "completed", "achieved", "success"):
        return True
    notes = [n for n in (turn.get("memoryNotesWritten") or ()) if isinstance(n, dict) and str(n.get("fact") or "").strip()]
    obs_b = turn.get("observationBefore") if isinstance(turn.get("observationBefore"), dict) else {}
    obs_a = turn.get("observationAfter") if isinstance(turn.get("observationAfter"), dict) else {}
    hb = str(obs_b.get("surfaceHash") or "").strip()
    ha = str(obs_a.get("surfaceHash") or "").strip()
    if notes and bool(turn.get("uiChanged")) and hb and ha and ha != hb:
        return True
    return False


def _render_clean_v32_turn(
    *,
    turn: dict[str, Any],
    run_dir: Path,
    sc_dir: Path,
    out_dir: Path,
    run_id: str,
    sc_id: str,
    expect_think: bool,
    scratchpad_override: Sequence[str],
    expose_narrative_search: bool = True,
    attempt: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Render a clean `v3.2` context (pixel coords, stripped MRS directives, strict causal scratchpad & `<= attempt`)."""
    img_src = _resolve_step_screenshot(run_dir, sc_dir, {"screenshotPath": turn.get("beforeScreenshotPath")})
    if img_src is None or not img_src.is_file():
        return None
    rel_img = _copy_verified_image(img_src, out_dir, f"{run_id}/{sc_id}")
    if rel_img is None:
        return None

    obs_b = turn.get("observationBefore") or {}
    surface_mode = _resolve_raw_surface_mode(obs_b)
    is_pixel = surface_mode == "pixel"
    vp = obs_b.get("viewport") or {}
    vw = max(1, int(vp.get("width") or (240 if is_pixel else 1280)))
    vh = max(1, int(vp.get("height") or (160 if is_pixel else 800)))

    elem_detail = _render_raw_elements_block_detailed(obs_b, coord_space="pixel", prompt_mode="v3.2")
    expose_inspect_zone = bool((not is_pixel) and len(elem_detail["truncated_zones"]) > 0)
    run_policy = turn.get("runPolicy") if isinstance(turn.get("runPolicy"), dict) else None
    goal_text = _extract_raw_turn_goal(turn, attempt=attempt)
    forbidden_patterns = _extract_forbidden_patterns(turn, attempt=attempt)
    obs_keys = [str(k).strip() for k in (obs_b.get("availableKeys") or []) if str(k).strip()]

    sys_prompt, allowed_caps = build_atomic_system_prompt_v32(
        surface_mode=surface_mode,
        run_policy=run_policy,
        expose_inspect_zone=expose_inspect_zone,
        expose_narrative_search=expose_narrative_search,
        forbidden_patterns=forbidden_patterns,
        available_keys=obs_keys or None,
        goal=goal_text,
    )

    clean_turn = dict(turn)
    raw_wm = str(turn.get("workingMemoryDigest") or "")
    clean_turn["workingMemoryDigest"] = strip_meta_recovery_directives(raw_wm)
    raw_adv = str(turn.get("progressAdvisory") or "")
    if raw_adv:
        cleaned_adv = strip_meta_recovery_directives(raw_adv)
        clean_turn["progressAdvisory"] = "" if cleaned_adv == "(empty)" else cleaned_adv

    user_text = _build_raw_turn_user_prompt(
        turn=clean_turn,
        is_pixel=is_pixel,
        surface_mode=surface_mode,
        enable_thinking=expect_think,
        rendered_elems=elem_detail["rendered"],
        scratchpad_override=list(scratchpad_override),
        include_dual_frame=False,
        coord_space="pixel",
        prompt_mode="v3.2",
        attempt=attempt,
        enabled_total=elem_detail["enabled_total"],
        disabled_total=elem_detail["disabled_total"],
    )
    if find_mrs_directive_leaks(user_text):
        return None

    declared_keys = [k.lower() for k in obs_keys] or extract_declared_keys_from_prompt(user_text)
    reg_macros = sorted(extract_registered_macros_from_prompt(user_text))
    grounded_places = extract_grounded_place_ids_from_prompt(user_text)

    vis_text = " | ".join(
        str(b.get("text") or "").strip()
        for b in (obs_b.get("visibleTextBlocks") or [])[:8]
        if isinstance(b, dict) and str(b.get("text") or "").strip()
    )

    return {
        "sys_prompt": sys_prompt,
        "user_text": user_text,
        "images": [rel_img],
        "img_sha256": hashlib.sha256(img_src.read_bytes()).hexdigest(),
        "surface_mode": surface_mode,
        "is_pixel": is_pixel,
        "viewport": (vw, vh),
        "actionable_refs": elem_detail["actionable_refs"],
        "visible_refs": elem_detail["visible_refs"],
        "elem_map": elem_detail["elem_map"],
        "allowed_caps": allowed_caps,
        "declared_keys": declared_keys if is_pixel else (declared_keys if obs_keys else None),
        "reg_macros": reg_macros,
        "grounded_places": grounded_places,
        "clean_wm": clean_turn["workingMemoryDigest"],
        "vis_text": vis_text,
        "obs_elements": [e for e in (obs_b.get("elements") or []) if isinstance(e, dict)],
    }


def _build_validated_reply(
    *,
    decision: dict[str, Any],
    think_text: str,
    ctx: dict[str, Any],
    cfg: StrategicDepthConfig,
    approved_memory_notes: Any = None,
) -> tuple[str | None, dict[str, Any]]:
    dec = dict(decision)
    dec.pop("decisionAudit", None)
    if dec.get("mode") in ("act", "run_macro"):
        if approved_memory_notes is not None:
            raw_notes = list(approved_memory_notes) if isinstance(approved_memory_notes, list) else []
        else:
            raw_notes = dec.get("memoryNotes") if isinstance(dec.get("memoryNotes"), list) else []
        clean_notes, _ = sanitize_memory_notes_transient_refs(
            raw_notes,
            element_names_by_ref=ctx["elem_map"] if (not ctx["is_pixel"] and ctx["elem_map"]) else None,
            allowed_episode_place_ids=ctx["grounded_places"],
        )
        dec["memoryNotes"] = clean_notes
    js = json.dumps(dec, ensure_ascii=False, separators=(",", ":"))
    reply = f"<think>\n{think_text}\n</think>\n{js}"
    vr = validate_atomic_sft_reply(
        reply,
        valid_refs=ctx["actionable_refs"] if not ctx["is_pixel"] else None,
        expect_think=True,
        min_think_chars=cfg.deep_think_min_chars,
        max_think_chars=cfg.deep_think_max_chars,
        strict_json=True,
        declared_keys=ctx["declared_keys"],
        registered_macros=ctx["reg_macros"],
        forbid_transient_memory_refs=True,
        allowed_episode_place_ids=ctx["grounded_places"],
        prompt_mode="v3.2",
        allowed_capabilities=ctx["allowed_caps"],
        coord_space="pixel",
        viewport=ctx["viewport"],
    )
    if not vr.get("ok"):
        return None, vr
    return reply, vr


def _load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        obj = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        return obj if isinstance(obj, dict) else None
    except ValueError:
        return None


def _pick_distractor_choice_action(
    *,
    ctx: dict[str, Any],
    chosen_action: dict[str, Any] | None,
    cfg: StrategicDepthConfig,
) -> tuple[dict[str, Any] | None, str]:
    """Select a wrong enabled distractor element on the SAME context for blind-guess DPO rejected."""
    chosen_ref = str((chosen_action or {}).get("ref") or "").strip()
    actionable = set(ctx.get("actionable_refs") or [])
    candidates: list[tuple[str, str]] = []
    for el in ctx.get("obs_elements") or []:
        ref = str(el.get("ref") or "").strip()
        if not ref or ref == chosen_ref or (actionable and ref not in actionable):
            continue
        if el.get("disabled"):
            continue
        name = str(el.get("name") or el.get("text") or "").strip()
        if not name or _is_chrome_name(name, cfg):
            continue
        candidates.append((ref, name))
    if not candidates:
        return None, ""
    # Prefer a competing present/submit button or non-chosen option
    for ref, name in candidates:
        if any(tok.lower() in name.lower() for tok in cfg.narrative_present_action_tokens):
            return {"op": "click", "ref": ref}, name
    ref, name = candidates[0]
    return {"op": "click", "ref": ref}, name


def _pick_blind_tactical_rejected_action(
    *,
    ctx: dict[str, Any],
    chosen_action: dict[str, Any],
    cfg: StrategicDepthConfig,
) -> tuple[dict[str, Any] | None, str, str]:
    """Select a realistic same-context rejected action for tactical DPO (`visible` disabled ref, premature pass, or wait)."""
    chosen_ref = str(chosen_action.get("ref") or "").strip()
    chosen_op = str(chosen_action.get("op") or "").strip().lower()
    obs_els = ctx.get("obs_elements") or []
    actionable = set(ctx.get("actionable_refs") or [])
    visible_refs = set(ctx.get("visible_refs") or [])

    # Priority 1 (`P1-2`): Disabled non-chrome tactical element STRICTLY inside rendered `visible_refs`!
    for el in obs_els:
        if not el.get("disabled"):
            continue
        ref = str(el.get("ref") or "").strip()
        name = str(el.get("name") or el.get("text") or "").strip()
        if not ref or ref == chosen_ref or ref not in visible_refs or not name or _is_chrome_name(name, cfg):
            continue
        return {"op": "click", "ref": ref}, name, "blind_click_disabled"

    # Priority 2: Premature empty pass/skip control when chosen action is a real non-pass play
    chosen_lbl = (ctx.get("elem_map") or {}).get(chosen_ref, "")
    if chosen_op != "wait" and not _is_pass_name(chosen_lbl, cfg):
        for el in obs_els:
            if el.get("disabled"):
                continue
            ref = str(el.get("ref") or "").strip()
            name = str(el.get("name") or el.get("text") or "").strip()
            if not ref or ref == chosen_ref or (actionable and ref not in actionable):
                continue
            if _is_pass_name(name, cfg):
                return {"op": "click", "ref": ref}, name, "premature_empty_pass"

    # Priority 3: Passive hesitation wait on a clear active tactical turn
    if chosen_op != "wait":
        return {"op": "wait", "ms": 2000}, "wait(2000ms)", "blind_hesitation_wait"
    return None, "", ""


def mine_narrative_retrieval_samples(
    run_dirs: Sequence[Path | str],
    out_dir: Path | str,
    *,
    cfg: StrategicDepthConfig | None = None,
    stats: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Mine multi-step `memory.search_narrative` causal-chain SFT + same-context DPO pairs from live runs."""
    c = cfg or StrategicDepthConfig()
    st = stats if stats is not None else {}
    for k in (
        "narrative_real_tool_turns_found",
        "narrative_chain_sft_tool_call",
        "narrative_chain_sft_post_tool_act",
        "narrative_grounded_puzzle_sft",
        "narrative_dpo_from_real_tool",
        "narrative_dpo_from_grounded_choice",
        "narrative_skipped_dedup",
        "narrative_skipped_validation",
        "narrative_skipped_not_dispatched",
        "narrative_skipped_outcome_gate",
        "narrative_skipped_ambiguous_receipt",
        "narrative_skipped_tool_dependency",
    ):
        st.setdefault(k, 0)

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    sft_samples: list[dict[str, Any]] = []
    dpo_pairs: list[dict[str, Any]] = []
    seen_sft_keys: set[tuple[str, str, str]] = set()
    seen_dpo_keys: set[tuple[str, str]] = set()

    for raw_dir in run_dirs:
        run_dir = Path(raw_dir)
        if not run_dir.is_dir():
            continue
        run_id = run_dir.name
        run_summary = _load_json_if_exists(run_dir / "summary.json")
        run_sft_cnt = 0
        run_dpo_cnt = 0

        for raw_path in sorted(run_dir.glob("*/sft_raw_turns.jsonl")):
            sc_dir = raw_path.parent
            sc_id = sc_dir.name
            turns = [
                json.loads(ln)
                for ln in raw_path.read_text(encoding="utf-8", errors="replace").splitlines()
                if ln.strip()
            ]
            if not turns:
                continue

            ep_summary = _load_json_if_exists(sc_dir / "match-summary.json")
            episode_passed_outcome_gate = True
            if c.strict_outcome_gate:
                gate = evaluate_episode_outcome_gate(
                    turns,
                    episode_summary=ep_summary,
                    run_summary=run_summary,
                    scenario_id=sc_id,
                    strict_outcome_gate=True,
                )
                episode_passed_outcome_gate = bool(gate.get("allow_sft_positive"))
                # P1-3: Strict whole-episode positive outcome hard gate — NEVER exempt a failing or unknown-outcome
                # episode via local step progress or search hits!
                if not episode_passed_outcome_gate:
                    st["narrative_skipped_outcome_gate"] += len(turns)
                    continue

            fidget_map = detect_reversible_ui_fidget_steps(turns)

            for t_idx, turn in enumerate(turns):
                if t_idx in fidget_map:
                    continue
                disp_ok, _ = _is_turn_dispatched_and_allowed(turn)
                if not disp_ok:
                    st["narrative_skipped_not_dispatched"] += 1
                    continue

                game_id = str(turn.get("gameId") or "unknown").strip() or "unknown"
                session_id = str(turn.get("sessionId") or f"{run_id}:{sc_id}")
                step_idx = int(turn.get("stepIndex") or (t_idx + 1))

                raw_atts = [a for a in (turn.get("llmAttempts") or []) if isinstance(a, dict)]
                sorted_atts = _sort_attempts_monotonic(raw_atts)
                turn_sp = [str(x).strip() for x in (turn.get("toolScratchpad") or []) if str(x).strip()]

                has_any_tool_call = any(str(a.get("phase") or "") == "tool_call" for a in sorted_atts)
                has_sn_in_turn = any(
                    str(a.get("phase") or "") == "tool_call"
                    and str(a.get("toolCapability") or (a.get("parsedDecision") or {}).get("capability") or "")
                    == "memory.search_narrative"
                    for a in sorted_atts
                )

                # --- Path 1: Real multi-step `memory.search_narrative` -> `accepted_act` causal chains ---
                if has_sn_in_turn:
                    if run_sft_cnt >= c.max_narrative_chain_sft_per_run and run_dpo_cnt >= c.max_narrative_dpo_per_run:
                        # P1-1: NEVER fall through from a real search_narrative turn into synthetic Path 2!
                        continue
                    st["narrative_real_tool_turns_found"] += 1

                    # Pre-verify strict per-attempt receipt attribution (`P0-1`) & local chain verification (`P1-3`)
                    dry_cursor = 0
                    dry_running_sp: list[str] = []
                    att_trace: list[tuple[dict[str, Any], list[str], list[str], bool]] = []
                    chain_ambiguous = False
                    verified_sn_receipts: list[str] = []
                    for pos_a, att in enumerate(sorted_atts):
                        ph = str(att.get("phase") or "").strip()
                        pd_a = att.get("parsedDecision") if isinstance(att.get("parsedDecision"), dict) else {}
                        cap_a = str(att.get("toolCapability") or pd_a.get("capability") or "").strip()
                        rem_same_cap = (
                            sum(
                                1
                                for later in sorted_atts[pos_a:]
                                if str(later.get("phase") or "").strip() == "tool_call"
                                and str(later.get("toolCapability") or (later.get("parsedDecision") or {}).get("capability") or "").strip() == cap_a
                            )
                            if ph == "tool_call" and cap_a
                            else None
                        )
                        pre_sp = list(dry_running_sp)
                        added_sp, added_rec, dry_cursor, attr_ok = advance_causal_scratchpad_strict(
                            attempt=att,
                            phase=ph,
                            turn_scratchpad=turn_sp,
                            sp_cursor=dry_cursor,
                            remaining_same_cap_calls=rem_same_cap,
                        )
                        if ph == "tool_call" and not attr_ok:
                            chain_ambiguous = True
                            break
                        att_trace.append((att, pre_sp, added_rec, attr_ok))
                        dry_running_sp.extend(added_sp)
                        if ph == "tool_call" and cap_a == "memory.search_narrative":
                            verified_sn_receipts.extend(added_rec)

                    if chain_ambiguous:
                        st["narrative_skipped_ambiguous_receipt"] += 1
                        continue

                    # P1-3: Episode-level positive outcome was already enforced above; in addition, EVERY individual
                    # `memory.search_narrative` tool call MUST still verify non-empty hits in its own causal receipt!

                    # Find final accepted action for DPO distractor selection
                    final_accepted_act: dict[str, Any] | None = None
                    for a in reversed(sorted_atts):
                        if str(a.get("phase") or "") in ("accepted_act", "accepted_macro"):
                            pd = a.get("parsedDecision") if isinstance(a.get("parsedDecision"), dict) else {}
                            if isinstance(pd.get("action"), dict):
                                final_accepted_act = pd["action"]
                            break
                    if final_accepted_act is None and isinstance((turn.get("chosenPayload") or {}).get("action"), dict):
                        final_accepted_act = turn["chosenPayload"]["action"]

                    saw_sn = False
                    for att, visible_sp, att_added_rec, _ in att_trace:
                        phase = str(att.get("phase") or "").strip()
                        pd = att.get("parsedDecision") if isinstance(att.get("parsedDecision"), dict) else {}
                        raw_out = str(att.get("rawOutput") or "")
                        att_think, att_rec = _extract_think_and_json(raw_out)
                        dec = dict(att_rec or pd)

                        if phase == "tool_call":
                            cap = str(att.get("toolCapability") or dec.get("capability") or "").strip()
                            if cap == "memory.search_narrative":
                                # P1-3 per-call verification: THIS call's own receipt MUST carry verified non-empty hits!
                                if c.strict_outcome_gate:
                                    this_call_verified = any(_receipt_has_verified_hits(r_ln) for r_ln in att_added_rec)
                                    if not this_call_verified:
                                        st["narrative_skipped_outcome_gate"] += 1
                                        continue
                                inp = dec.get("input") if isinstance(dec.get("input"), dict) else {}
                                query = str(inp.get("query") or "").strip()
                                if query:
                                    ctx = _render_clean_v32_turn(
                                        turn=turn,
                                        run_dir=run_dir,
                                        sc_dir=sc_dir,
                                        out_dir=out_p,
                                        run_id=run_id,
                                        sc_id=sc_id,
                                        expect_think=True,
                                        scratchpad_override=visible_sp,
                                        expose_narrative_search=True,
                                        attempt=att,
                                    )
                                    if ctx is not None:
                                        dedup_k = (ctx["img_sha256"], "sn_tool", query.lower())
                                        if dedup_k in seen_sft_keys:
                                            st["narrative_skipped_dedup"] += 1
                                        else:
                                            tool_dec = {
                                                "mode": "tool_call",
                                                "capability": "memory.search_narrative",
                                                "input": {"query": query},
                                                "rationale": str(
                                                    dec.get("rationale")
                                                    or f"Retrieve archived narrative lines matching '{query}' before committing an action."
                                                ),
                                            }
                                            cand_names = [
                                                f"{r}:{ctx['elem_map'][r]}"
                                                for r in (ctx["actionable_refs"] or [])[:6]
                                                if r in ctx["elem_map"] and not _is_chrome_name(ctx["elem_map"][r], c)
                                            ]
                                            deep_th = format_structured_deep_think(
                                                raw_thought=att_think or str(att.get("thought") or ""),
                                                rationale=tool_dec["rationale"],
                                                action_brief=f'memory.search_narrative(query="{query}")',
                                                mode="narrative_tool",
                                                obs_summary=ctx["vis_text"][:220],
                                                memory_summary=ctx["clean_wm"][:200],
                                                candidate_summary="; ".join(cand_names)[:180],
                                                cfg=c,
                                            )
                                            reply, vr = _build_validated_reply(
                                                decision=tool_dec,
                                                think_text=deep_th,
                                                ctx=ctx,
                                                cfg=c,
                                            )
                                            if reply is not None:
                                                sample = _make_sample(
                                                    system_prompt=ctx["sys_prompt"],
                                                    user_text=ctx["user_text"],
                                                    assistant_reply=reply,
                                                    images=ctx["images"],
                                                    meta={
                                                        "stage": "atomic_v4_6_strategic_depth",
                                                        "source": "strategic_depth_augmenter",
                                                        "prompt_format_version": "v3.2",
                                                        "diagnostic_policy": "advisory_progress",
                                                        "category": "narrative_retrieval",
                                                        "subkind": "narrative_retrieval_tool_call",
                                                        "tool_capability": "memory.search_narrative",
                                                        "query": query,
                                                        "surface": ctx["surface_mode"],
                                                        "coord_space": "pixel",
                                                        "viewport": list(ctx["viewport"]),
                                                        "tier": "tier2_escalated",
                                                        "game_id": game_id,
                                                        "run_id": run_id,
                                                        "scenario_id": sc_id,
                                                        "step_index": step_idx,
                                                        "think_chars": vr["think_chars"],
                                                        "valid_refs": ctx["actionable_refs"] if not ctx["is_pixel"] else None,
                                                        "visible_refs": ctx["visible_refs"] if not ctx["is_pixel"] else None,
                                                        "allowed_capabilities": ctx["allowed_caps"],
                                                        "element_names_by_ref": ctx["elem_map"] if not ctx["is_pixel"] else None,
                                                        "group_key": f"narr:{session_id}",
                                                    },
                                                )
                                                if audit_atomic_sample_m2_6(sample).get("ok"):
                                                    if run_sft_cnt < c.max_narrative_chain_sft_per_run:
                                                        sft_samples.append(sample)
                                                        seen_sft_keys.add(dedup_k)
                                                        st["narrative_chain_sft_tool_call"] += 1
                                                        run_sft_cnt += 1
                                                    saw_sn = True

                                                    # Build format-symmetric Same-Context DPO (`P1-2`):
                                                    # both chosen and rejected carry natural 3-bullet `<think>...</think>`!
                                                    if run_dpo_cnt < c.max_narrative_dpo_per_run:
                                                        dpo_k = (ctx["img_sha256"], query.lower())
                                                        if dpo_k not in seen_dpo_keys:
                                                            dist_act, dist_lbl = _pick_distractor_choice_action(
                                                                ctx=ctx,
                                                                chosen_action=final_accepted_act,
                                                                cfg=c,
                                                            )
                                                            if dist_act is not None:
                                                                rej_th, rej_rat = format_realistic_rejected_think(
                                                                    rejected_kind="narrative_skip_retrieval",
                                                                    target_label=dist_lbl or str(dist_act.get("ref") or ""),
                                                                    action_brief=_format_action_brief(dist_act, ctx["elem_map"]),
                                                                    obs_summary=ctx["vis_text"][:180],
                                                                    candidate_summary="; ".join(cand_names[:4]),
                                                                    cfg=c,
                                                                )
                                                                rej_dec = {
                                                                    "mode": "act",
                                                                    "action": dist_act,
                                                                    "goalStatus": "in_progress",
                                                                    "rationale": rej_rat,
                                                                    "memoryNotes": [],
                                                                }
                                                                rej_reply = f"<think>\n{rej_th}\n</think>\n{json.dumps(rej_dec, ensure_ascii=False, separators=(',', ':'))}"
                                                                dpo_row = {
                                                                    "messages": sample["messages"],
                                                                    "rejected_response": rej_reply,
                                                                    "images": list(ctx["images"]),
                                                                    "dpo_meta": {
                                                                        **sample["sash_meta"],
                                                                        "subkind": "narrative_retrieval_vs_blind_guess_dpo",
                                                                        "dpo_origin": "real_search_narrative_turn",
                                                                        "rejected_kind": "narrative_skip_retrieval",
                                                                        "rejected_target": dist_lbl or str(dist_act.get("ref") or ""),
                                                                        "require_think_parity": True,
                                                                    },
                                                                }
                                                                if audit_atomic_sample_m2_6(dpo_row).get("ok"):
                                                                    dpo_pairs.append(dpo_row)
                                                                    seen_dpo_keys.add(dpo_k)
                                                                    st["narrative_dpo_from_real_tool"] += 1
                                                                    run_dpo_cnt += 1
                                                else:
                                                    st["narrative_skipped_validation"] += 1
                                            else:
                                                st["narrative_skipped_validation"] += 1

                        elif saw_sn and phase in ("accepted_act", "accepted_macro") and run_sft_cnt < c.max_narrative_chain_sft_per_run:
                            ctx = _render_clean_v32_turn(
                                turn=turn,
                                run_dir=run_dir,
                                sc_dir=sc_dir,
                                out_dir=out_p,
                                run_id=run_id,
                                sc_id=sc_id,
                                expect_think=True,
                                scratchpad_override=visible_sp,
                                expose_narrative_search=True,
                                attempt=att,
                            )
                            if ctx is not None and isinstance(dec.get("action"), dict):
                                act_obj = dict(dec["action"])
                                act_sig = json.dumps(act_obj, sort_keys=True, ensure_ascii=False)
                                dedup_k = (ctx["img_sha256"], "sn_post_act", act_sig)
                                if dedup_k in seen_sft_keys:
                                    st["narrative_skipped_dedup"] += 1
                                else:
                                    post_dec = {
                                        "mode": "act",
                                        "action": act_obj,
                                        "goalStatus": str(dec.get("goalStatus") or turn.get("chosenGoalStatus") or "in_progress"),
                                        "rationale": str(dec.get("rationale") or turn.get("chosenRationale") or "Execute verified action grounded in retrieved narrative record."),
                                        "memoryNotes": [],
                                    }
                                    act_brief = _format_action_brief(act_obj, ctx["elem_map"])
                                    sp_excerpt = " | ".join(visible_sp[-2:])[:240]
                                    deep_th = format_structured_deep_think(
                                        raw_thought=att_think or str(turn.get("chosenThought") or ""),
                                        rationale=post_dec["rationale"],
                                        action_brief=act_brief,
                                        mode="narrative_post_tool",
                                        obs_summary=ctx["vis_text"][:180],
                                        memory_summary=sp_excerpt,
                                        candidate_summary="",
                                        cfg=c,
                                    )
                                    reply, vr = _build_validated_reply(
                                        decision=post_dec,
                                        think_text=deep_th,
                                        ctx=ctx,
                                        cfg=c,
                                        approved_memory_notes=turn.get("memoryNotesWritten"),
                                    )
                                    if reply is not None:
                                        sample = _make_sample(
                                            system_prompt=ctx["sys_prompt"],
                                            user_text=ctx["user_text"],
                                            assistant_reply=reply,
                                            images=ctx["images"],
                                            meta={
                                                "stage": "atomic_v4_6_strategic_depth",
                                                "source": "strategic_depth_augmenter",
                                                "prompt_format_version": "v3.2",
                                                "diagnostic_policy": "advisory_progress",
                                                "category": "narrative_retrieval",
                                                "subkind": "narrative_retrieval_post_tool_act",
                                                "surface": ctx["surface_mode"],
                                                "coord_space": "pixel",
                                                "viewport": list(ctx["viewport"]),
                                                "tier": "tier2_escalated",
                                                "game_id": game_id,
                                                "run_id": run_id,
                                                "scenario_id": sc_id,
                                                "step_index": step_idx,
                                                "think_chars": vr["think_chars"],
                                                "valid_refs": ctx["actionable_refs"] if not ctx["is_pixel"] else None,
                                                "visible_refs": ctx["visible_refs"] if not ctx["is_pixel"] else None,
                                                "allowed_capabilities": ctx["allowed_caps"],
                                                "element_names_by_ref": ctx["elem_map"] if not ctx["is_pixel"] else None,
                                                "group_key": f"narr:{session_id}",
                                            },
                                        )
                                        if audit_atomic_sample_m2_6(sample).get("ok"):
                                            sft_samples.append(sample)
                                            seen_sft_keys.add(dedup_k)
                                            st["narrative_chain_sft_post_tool_act"] += 1
                                            run_sft_cnt += 1
                                        else:
                                            st["narrative_skipped_validation"] += 1
                                    else:
                                        st["narrative_skipped_validation"] += 1
                    continue

                # --- Path 2: Non-search turns (STRICTLY blocked on non-winning episodes `P1-3` & tool-dependent turns `P1-1`!) ---
                if not episode_passed_outcome_gate:
                    st["narrative_skipped_outcome_gate"] += 1
                    continue
                if has_any_tool_call or turn_sp:
                    st["narrative_skipped_tool_dependency"] += 1
                    continue

                obs_b = turn.get("observationBefore") or {}
                wm_raw = strip_meta_recovery_directives(str(turn.get("workingMemoryDigest") or ""))
                vis_all = " ".join(
                    str(b.get("text") or "")
                    for b in (obs_b.get("visibleTextBlocks") or [])
                    if isinstance(b, dict)
                )
                chosen_act = (turn.get("chosenPayload") or {}).get("action")
                if not isinstance(chosen_act, dict) or not chosen_act.get("op"):
                    continue
                chosen_op = str(chosen_act.get("op") or "").strip().lower()
                is_parser_type = chosen_op == "type" and bool(str(chosen_act.get("text") or "").strip())
                has_narr_cue = any(cue.lower() in (vis_all + " " + wm_raw).lower() for cue in c.narrative_scene_cues)

                if is_parser_type and run_sft_cnt < c.max_narrative_chain_sft_per_run:
                    ctx = _render_clean_v32_turn(
                        turn=turn,
                        run_dir=run_dir,
                        sc_dir=sc_dir,
                        out_dir=out_p,
                        run_id=run_id,
                        sc_id=sc_id,
                        expect_think=True,
                        scratchpad_override=[],
                        expose_narrative_search=True,
                    )
                    if ctx is not None:
                        act_sig = json.dumps(chosen_act, sort_keys=True, ensure_ascii=False)
                        dedup_k = (ctx["img_sha256"], "parser_puzzle", act_sig)
                        if dedup_k not in seen_sft_keys:
                            p_dec = {
                                "mode": "act",
                                "action": dict(chosen_act),
                                "goalStatus": str(turn.get("chosenGoalStatus") or "in_progress"),
                                "rationale": str(turn.get("chosenRationale") or f'Submit parser command "{chosen_act.get("text")}" based on room description and inventory.'),
                                "memoryNotes": [],
                            }
                            deep_th = format_structured_deep_think(
                                raw_thought=str(turn.get("chosenThought") or ""),
                                rationale=p_dec["rationale"],
                                action_brief=_format_action_brief(chosen_act, ctx["elem_map"]),
                                mode="narrative_post_tool",
                                obs_summary=ctx["vis_text"][:220],
                                memory_summary=ctx["clean_wm"][:200],
                                candidate_summary="",
                                cfg=c,
                            )
                            reply, vr = _build_validated_reply(
                                decision=p_dec,
                                think_text=deep_th,
                                ctx=ctx,
                                cfg=c,
                                approved_memory_notes=turn.get("memoryNotesWritten"),
                            )
                            if reply is not None:
                                sample = _make_sample(
                                    system_prompt=ctx["sys_prompt"],
                                    user_text=ctx["user_text"],
                                    assistant_reply=reply,
                                    images=ctx["images"],
                                    meta={
                                        "stage": "atomic_v4_6_strategic_depth",
                                        "source": "strategic_depth_augmenter",
                                        "prompt_format_version": "v3.2",
                                        "diagnostic_policy": "advisory_progress",
                                        "category": "narrative_retrieval",
                                        "subkind": "parser_if_puzzle_deep_think_sft",
                                        "surface": ctx["surface_mode"],
                                        "coord_space": "pixel",
                                        "viewport": list(ctx["viewport"]),
                                        "tier": "tier2_escalated",
                                        "game_id": game_id,
                                        "run_id": run_id,
                                        "scenario_id": sc_id,
                                        "step_index": step_idx,
                                        "think_chars": vr["think_chars"],
                                        "valid_refs": ctx["actionable_refs"] if not ctx["is_pixel"] else None,
                                        "visible_refs": ctx["visible_refs"] if not ctx["is_pixel"] else None,
                                        "allowed_capabilities": ctx["allowed_caps"],
                                        "element_names_by_ref": ctx["elem_map"] if not ctx["is_pixel"] else None,
                                        "group_key": f"narr:{session_id}",
                                    },
                                )
                                if audit_atomic_sample_m2_6(sample).get("ok"):
                                    sft_samples.append(sample)
                                    seen_sft_keys.add(dedup_k)
                                    st["narrative_grounded_puzzle_sft"] += 1
                                    run_sft_cnt += 1
                    continue

                if (
                    has_narr_cue
                    and len(wm_raw) >= c.min_memory_chars_for_narrative_dpo
                    and run_dpo_cnt < c.max_narrative_dpo_per_run
                    and bool(turn.get("uiChanged"))
                ):
                    els = [
                        e
                        for e in (obs_b.get("elements") or [])
                        if isinstance(e, dict)
                        and not e.get("disabled")
                        and not _is_chrome_name(str(e.get("name") or ""), c)
                    ]
                    if len(els) < 2:
                        continue
                    visible_opt_labels = [str(e.get("name") or "").strip() for e in els[:8] if str(e.get("name") or "").strip()]
                    has_present_option = any(
                        any(tok.lower() in lbl.lower() for tok in c.narrative_present_action_tokens)
                        for lbl in visible_opt_labels
                    )
                    has_question_cue = ("?" in vis_all) or ("？" in vis_all) or has_present_option
                    if not has_question_cue:
                        continue

                    # P1-1: Strictly derive pre-tool query ONLY from pre-decision visible text/options + pre-turn memory!
                    query_term = _extract_grounded_query_term(
                        working_memory=wm_raw,
                        visible_text=vis_all,
                        visible_option_labels=visible_opt_labels,
                        pre_decision_only=True,
                    )
                    if not query_term:
                        continue

                    ctx = _render_clean_v32_turn(
                        turn=turn,
                        run_dir=run_dir,
                        sc_dir=sc_dir,
                        out_dir=out_p,
                        run_id=run_id,
                        sc_id=sc_id,
                        expect_think=True,
                        scratchpad_override=[],
                        expose_narrative_search=True,
                    )
                    if ctx is None:
                        continue
                    dpo_k = (ctx["img_sha256"], query_term.lower())
                    if dpo_k in seen_dpo_keys:
                        continue
                    dist_act, dist_lbl = _pick_distractor_choice_action(ctx=ctx, chosen_action=chosen_act, cfg=c)
                    if dist_act is None:
                        continue

                    cand_preview = ", ".join(visible_opt_labels[:4])
                    tool_dec = {
                        "mode": "tool_call",
                        "capability": "memory.search_narrative",
                        "input": {"query": query_term},
                        "rationale": f"Retrieve archived dialogue or evidence lines matching '{query_term}' before choosing among visible options.",
                    }
                    # P1-1: ZERO post-hoc `chosenThought` / `chosenRationale` / `chosen_lbl` in pre-tool `<think>`!
                    deep_th = format_structured_deep_think(
                        raw_thought="",
                        rationale=tool_dec["rationale"],
                        action_brief=f'memory.search_narrative(query="{query_term}")',
                        mode="narrative_tool",
                        obs_summary=ctx["vis_text"][:200],
                        memory_summary=ctx["clean_wm"][:200],
                        candidate_summary=f"Visible competing options: {cand_preview}",
                        cfg=c,
                    )
                    chosen_reply, vr = _build_validated_reply(
                        decision=tool_dec,
                        think_text=deep_th,
                        ctx=ctx,
                        cfg=c,
                    )
                    if chosen_reply is None:
                        st["narrative_skipped_validation"] += 1
                        continue
                    rej_th, rej_rat = format_realistic_rejected_think(
                        rejected_kind="narrative_skip_retrieval",
                        target_label=dist_lbl or str(dist_act.get("ref") or ""),
                        action_brief=_format_action_brief(dist_act, ctx["elem_map"]),
                        obs_summary=ctx["vis_text"][:180],
                        candidate_summary=cand_preview,
                        cfg=c,
                    )
                    rej_dec = {
                        "mode": "act",
                        "action": dist_act,
                        "goalStatus": "in_progress",
                        "rationale": rej_rat,
                        "memoryNotes": [],
                    }
                    rej_reply = f"<think>\n{rej_th}\n</think>\n{json.dumps(rej_dec, ensure_ascii=False, separators=(',', ':'))}"
                    sample_msgs = [
                        {"role": "system", "content": ctx["sys_prompt"]},
                        {"role": "user", "content": ctx["user_text"]},
                        {"role": "assistant", "content": chosen_reply},
                    ]
                    dpo_row = {
                        "messages": sample_msgs,
                        "rejected_response": rej_reply,
                        "images": list(ctx["images"]),
                        "dpo_meta": {
                            "stage": "atomic_v4_6_strategic_depth",
                            "source": "strategic_depth_augmenter",
                            "prompt_format_version": "v3.2",
                            "diagnostic_policy": "advisory_progress",
                            "category": "narrative_retrieval",
                            "subkind": "narrative_retrieval_vs_blind_guess_dpo",
                            "dpo_origin": "grounded_memory_evidence_choice",
                            "query": query_term,
                            "rejected_kind": "narrative_skip_retrieval",
                            "rejected_target": dist_lbl or str(dist_act.get("ref") or ""),
                            "require_think_parity": True,
                            "surface": ctx["surface_mode"],
                            "coord_space": "pixel",
                            "viewport": list(ctx["viewport"]),
                            "tier": "tier2_escalated",
                            "game_id": game_id,
                            "run_id": run_id,
                            "scenario_id": sc_id,
                            "step_index": step_idx,
                            "think_chars": vr["think_chars"],
                            "valid_refs": ctx["actionable_refs"] if not ctx["is_pixel"] else None,
                            "visible_refs": ctx["visible_refs"] if not ctx["is_pixel"] else None,
                            "allowed_capabilities": ctx["allowed_caps"],
                            "element_names_by_ref": ctx["elem_map"] if not ctx["is_pixel"] else None,
                            "group_key": f"narr:{session_id}",
                        },
                    }
                    if audit_atomic_sample_m2_6(dpo_row).get("ok"):
                        dpo_pairs.append(dpo_row)
                        seen_dpo_keys.add(dpo_k)
                        st["narrative_dpo_from_grounded_choice"] += 1
                        run_dpo_cnt += 1
                    else:
                        st["narrative_skipped_validation"] += 1

    return {"sft_samples": sft_samples, "dpo_pairs": dpo_pairs, "stats": st}


def mine_tactical_depth_samples(
    *,
    live_run_dirs: Sequence[Path | str] = (),
    dataset_jsonl_paths: Sequence[Path | str] = (),
    dataset_image_roots: Sequence[Path | str] = (),
    out_dir: Path | str,
    cfg: StrategicDepthConfig | None = None,
    stats: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Mine concise deep-think (`200..600` chars) tactical SFT + same-context DPO pairs.

    Supports both:
    - Verified winning/progressing multi-candidate live runs (`sft_raw_turns.jsonl`)
    - OCR-grounded strategy/card video datasets (e.g. `walkthrough_video_v2` rows in existing staging JSONL)
    """
    c = cfg or StrategicDepthConfig()
    st = stats if stats is not None else {}
    for k in (
        "tactical_live_sft",
        "tactical_live_dpo",
        "tactical_dataset_sft",
        "tactical_dataset_dpo",
        "tactical_skipped_outcome_gate",
        "tactical_skipped_unknown_outcome",
        "tactical_skipped_few_candidates",
        "tactical_skipped_tool_dependency",
        "tactical_skipped_fidget",
        "tactical_skipped_not_dispatched",
        "tactical_skipped_validation",
        "tactical_skipped_missing_image",
        "tactical_skipped_dedup",
    ):
        st.setdefault(k, 0)

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    sft_samples: list[dict[str, Any]] = []
    dpo_pairs: list[dict[str, Any]] = []
    seen_sft_keys: set[tuple[str, str]] = set()
    seen_dpo_keys: set[tuple[str, str]] = set()

    # --- Source A: Verified winning/progressing live multi-candidate tactical runs ---
    for raw_dir in live_run_dirs:
        run_dir = Path(raw_dir)
        if not run_dir.is_dir():
            continue
        run_id = run_dir.name
        run_summary = _load_json_if_exists(run_dir / "summary.json")
        run_sft = 0
        run_dpo = 0

        for raw_path in sorted(run_dir.glob("*/sft_raw_turns.jsonl")):
            sc_dir = raw_path.parent
            sc_id = sc_dir.name
            turns = [
                json.loads(ln)
                for ln in raw_path.read_text(encoding="utf-8", errors="replace").splitlines()
                if ln.strip()
            ]
            if not turns:
                continue

            ep_summary = _load_json_if_exists(sc_dir / "match-summary.json")
            if c.strict_outcome_gate:
                gate = evaluate_episode_outcome_gate(
                    turns,
                    episode_summary=ep_summary,
                    run_summary=run_summary,
                    scenario_id=sc_id,
                    strict_outcome_gate=True,
                )
                if not gate.get("allow_sft_positive"):
                    st["tactical_skipped_outcome_gate"] += 1
                    continue

            fidget_map = detect_reversible_ui_fidget_steps(turns)

            for t_idx, turn in enumerate(turns):
                if run_sft >= c.max_tactical_sft_per_run and run_dpo >= c.max_tactical_dpo_per_run:
                    break
                if t_idx in fidget_map:
                    st["tactical_skipped_fidget"] += 1
                    continue
                disp_ok, _ = _is_turn_dispatched_and_allowed(turn)
                if not disp_ok:
                    st["tactical_skipped_not_dispatched"] += 1
                    continue

                chosen_act = (turn.get("chosenPayload") or {}).get("action")
                if not isinstance(chosen_act, dict) or not chosen_act.get("op"):
                    continue
                chosen_op = str(chosen_act.get("op") or "").strip().lower()
                if chosen_op == "wait":
                    continue

                # P1-1: Skip turns whose `chosenThought`/action depended on in-turn tool calls/scratchpad
                turn_has_tool_dep = bool(turn.get("toolScratchpad")) or any(
                    isinstance(a, dict) and str(a.get("phase") or "") == "tool_call"
                    for a in (turn.get("llmAttempts") or ())
                )
                if turn_has_tool_dep:
                    st["tactical_skipped_tool_dependency"] += 1
                    continue

                obs_b = turn.get("observationBefore") or {}
                raw_els = [e for e in (obs_b.get("elements") or []) if isinstance(e, dict)]
                ena_non_chrome = [e for e in raw_els if not e.get("disabled") and not _is_chrome_name(str(e.get("name") or ""), c)]
                dis_non_chrome = [e for e in raw_els if e.get("disabled") and not _is_chrome_name(str(e.get("name") or ""), c)]
                raw_thought = str(turn.get("chosenThought") or "").strip()
                raw_rat = str(turn.get("chosenRationale") or "").strip()
                vis_all = " ".join(str(b.get("text") or "") for b in (obs_b.get("visibleTextBlocks") or []) if isinstance(b, dict))
                el_names_all = " ".join(str(e.get("name") or "") for e in raw_els)
                obs_tactical_signal = bool(
                    _TACTICAL_NUM_RE.search(vis_all + " " + el_names_all)
                    or len(dis_non_chrome) >= 1
                )
                has_tactical_signal = bool(
                    obs_tactical_signal
                    and (_TACTICAL_NUM_RE.search(raw_thought + " " + raw_rat + " " + vis_all) or len(dis_non_chrome) >= 1)
                )
                # P2-2: Require BOTH minimum enabled candidates AND tactical numeric/disabled signal!
                if len(ena_non_chrome) < c.min_enabled_candidates_for_tactical:
                    st["tactical_skipped_few_candidates"] += 1
                    continue
                if not has_tactical_signal:
                    continue

                ctx = _render_clean_v32_turn(
                    turn=turn,
                    run_dir=run_dir,
                    sc_dir=sc_dir,
                    out_dir=out_p,
                    run_id=run_id,
                    sc_id=sc_id,
                    expect_think=True,
                    scratchpad_override=[],
                    expose_narrative_search=True,
                )
                if ctx is None:
                    st["tactical_skipped_missing_image"] += 1
                    continue

                # Ensure chosen action ref (if any) is actually actionable in rendered prompt
                if chosen_act.get("ref") and ctx["actionable_refs"] and str(chosen_act["ref"]) not in set(ctx["actionable_refs"]):
                    st["tactical_skipped_validation"] += 1
                    continue

                game_id = str(turn.get("gameId") or "unknown").strip() or "unknown"
                session_id = str(turn.get("sessionId") or f"{run_id}:{sc_id}")
                step_idx = int(turn.get("stepIndex") or (t_idx + 1))

                act_sig = json.dumps(chosen_act, sort_keys=True, ensure_ascii=False)
                dedup_k = (ctx["img_sha256"], act_sig)
                if dedup_k in seen_sft_keys:
                    st["tactical_skipped_dedup"] += 1
                    continue

                cand_summary_parts = [
                    f"Enabled={len(ena_non_chrome)}, Disabled={len(dis_non_chrome)}"
                ]
                if dis_non_chrome:
                    dis_preview = ", ".join(_truncate_at_boundary(str(e.get("name") or ""), 28) for e in dis_non_chrome[:2])
                    cand_summary_parts.append(f"Disabled controls: {dis_preview}")
                if ena_non_chrome:
                    ena_preview = ", ".join(_truncate_at_boundary(str(e.get("name") or ""), 28) for e in ena_non_chrome[:3])
                    cand_summary_parts.append(f"Legal candidates: {ena_preview}")
                cand_summary = "; ".join(cand_summary_parts)

                dec = {
                    "mode": "act",
                    "action": dict(chosen_act),
                    "goalStatus": str(turn.get("chosenGoalStatus") or "in_progress"),
                    "rationale": raw_rat or f"Execute verified tactical action {_format_action_brief(chosen_act, ctx['elem_map'])}.",
                    "memoryNotes": [],
                }
                deep_th = format_structured_deep_think(
                    raw_thought=raw_thought,
                    rationale=dec["rationale"],
                    action_brief=_format_action_brief(chosen_act, ctx["elem_map"]),
                    mode="tactical",
                    obs_summary=ctx["vis_text"][:220],
                    memory_summary=ctx["clean_wm"][:200],
                    candidate_summary=cand_summary[:220],
                    cfg=c,
                )
                reply, vr = _build_validated_reply(
                    decision=dec,
                    think_text=deep_th,
                    ctx=ctx,
                    cfg=c,
                    approved_memory_notes=turn.get("memoryNotesWritten"),
                )
                if reply is None:
                    st["tactical_skipped_validation"] += 1
                    continue

                sample = _make_sample(
                    system_prompt=ctx["sys_prompt"],
                    user_text=ctx["user_text"],
                    assistant_reply=reply,
                    images=ctx["images"],
                    meta={
                        "stage": "atomic_v4_6_strategic_depth",
                        "source": "strategic_depth_augmenter",
                        "prompt_format_version": "v3.2",
                        "diagnostic_policy": "advisory_progress",
                        "category": "tier2_deep_tactical",
                        "subkind": "tactical_depth_live_sft",
                        "surface": ctx["surface_mode"],
                        "coord_space": "pixel",
                        "viewport": list(ctx["viewport"]),
                        "tier": "tier2_escalated",
                        "game_id": game_id,
                        "run_id": run_id,
                        "scenario_id": sc_id,
                        "step_index": step_idx,
                        "think_chars": vr["think_chars"],
                        "enabled_candidates": len(ena_non_chrome),
                        "disabled_candidates": len(dis_non_chrome),
                        "valid_refs": ctx["actionable_refs"] if not ctx["is_pixel"] else None,
                        "visible_refs": ctx["visible_refs"] if not ctx["is_pixel"] else None,
                        "allowed_capabilities": ctx["allowed_caps"],
                        "element_names_by_ref": ctx["elem_map"] if not ctx["is_pixel"] else None,
                        "group_key": f"tact:{session_id}",
                    },
                )
                if not audit_atomic_sample_m2_6(sample).get("ok"):
                    st["tactical_skipped_validation"] += 1
                    continue

                if run_sft < c.max_tactical_sft_per_run:
                    sft_samples.append(sample)
                    seen_sft_keys.add(dedup_k)
                    st["tactical_live_sft"] += 1
                    run_sft += 1

                # Same-context DPO (`P1-2`): format-matched natural `<think>...</think>` on BOTH chosen and rejected!
                if run_dpo < c.max_tactical_dpo_per_run:
                    rej_act, rej_lbl, rej_kind = _pick_blind_tactical_rejected_action(
                        ctx=ctx,
                        chosen_action=chosen_act,
                        cfg=c,
                    )
                    if rej_act is not None:
                        dpo_k = (ctx["img_sha256"], rej_kind)
                        if dpo_k not in seen_dpo_keys:
                            rej_th, rej_rat = format_realistic_rejected_think(
                                rejected_kind=rej_kind,
                                target_label=rej_lbl,
                                action_brief=_format_action_brief(rej_act, ctx["elem_map"]),
                                obs_summary=ctx["vis_text"][:180],
                                candidate_summary=cand_summary[:180],
                                cfg=c,
                            )
                            rej_dec = {
                                "mode": "act",
                                "action": rej_act,
                                "goalStatus": "in_progress",
                                "rationale": rej_rat,
                                "memoryNotes": [],
                            }
                            rej_reply = f"<think>\n{rej_th}\n</think>\n{json.dumps(rej_dec, ensure_ascii=False, separators=(',', ':'))}"
                            dpo_row = {
                                "messages": sample["messages"],
                                "rejected_response": rej_reply,
                                "images": list(ctx["images"]),
                                "dpo_meta": {
                                    **sample["sash_meta"],
                                    "subkind": f"tactical_{rej_kind}_dpo",
                                    "dpo_origin": "live_tactical_run",
                                    "rejected_kind": rej_kind,
                                    "rejected_target": rej_lbl,
                                    "require_think_parity": True,
                                },
                            }
                            if audit_atomic_sample_m2_6(dpo_row).get("ok"):
                                dpo_pairs.append(dpo_row)
                                seen_dpo_keys.add(dpo_k)
                                st["tactical_live_dpo"] += 1
                                run_dpo += 1

    # --- Source B: OCR-grounded strategy/card video datasets (e.g. `walkthrough_video_v2`) ---
    allowed_sources = {s.strip().lower() for s in c.dataset_tactical_sources if str(s).strip()}
    img_roots = [Path(r) for r in dataset_image_roots if Path(r).is_dir()]
    ds_sft_cnt = 0
    ds_dpo_cnt = 0
    explicit_win_outcomes = frozenset({"win", "won", "victory", "completed", "success"})

    for raw_jp in dataset_jsonl_paths:
        jp = Path(raw_jp)
        if not jp.is_file():
            continue
        candidate_roots = [jp.parent, *img_roots]
        with jp.open("r", encoding="utf-8", errors="replace") as fh:
            for ln in fh:
                if ds_sft_cnt >= c.max_dataset_tactical_sft and ds_dpo_cnt >= c.max_dataset_tactical_dpo:
                    break
                if not ln.strip():
                    continue
                row = json.loads(ln)
                meta = row.get("sash_meta") or {}
                src = str(meta.get("source") or "").strip().lower()
                if allowed_sources and src not in allowed_sources:
                    continue
                # P1-3: Strict whole-episode positive outcome hard gate — explicit negative/unknown outcomes are
                # UNCONDITIONALLY rejected even when `canonical_milestone_reached=True`; missing/empty outcome NEVER bypasses!
                negative_outcomes = frozenset(
                    {
                        "loss",
                        "defeat",
                        "failed",
                        "fail",
                        "draw",
                        "error",
                        "aborted",
                        "timeout_stalled",
                        "timeout",
                        "stalled",
                        "unknown",
                        "unknown_outcome",
                        "unknown_terminal",
                        "unverified",
                        "incomplete",
                        "interrupted",
                        "none",
                        "null",
                    }
                )
                ep_out = str(meta.get("episode_outcome") or "").strip().lower()
                if c.strict_outcome_gate:
                    if ep_out in negative_outcomes:
                        st["tactical_skipped_outcome_gate"] += 1
                        continue
                    has_explicit_win = (
                        ep_out in explicit_win_outcomes
                        or (
                            ep_out in ("max_steps", "milestone_progress", "autonomous")
                            and meta.get("canonical_milestone_reached") is True
                        )
                    )
                    if not has_explicit_win:
                        st["tactical_skipped_unknown_outcome"] += 1
                        continue

                msgs = row.get("messages") or []
                if len(msgs) < 3:
                    continue
                sys_txt = str(msgs[0].get("content") or "")
                usr_txt = str(msgs[1].get("content") or "")
                ast_txt = str(msgs[2].get("content") or "")
                if find_mrs_directive_leaks(usr_txt) or "OPEN DIAGNOSTIC ASSESSMENT:" in usr_txt:
                    continue

                raw_think, rec = _extract_think_and_json(ast_txt)
                if not isinstance(rec, dict) or rec.get("mode") != "act" or not isinstance(rec.get("action"), dict):
                    continue
                act = dict(rec["action"])
                op = str(act.get("op") or "").strip().lower()
                if op == "wait":
                    continue
                # Require grounded tactical numeric/resource reasoning in OCR or teacher thought
                if not _TACTICAL_NUM_RE.search(raw_think + " " + usr_txt + " " + str(rec.get("rationale") or "")):
                    continue

                raw_imgs = [str(im) for im in (row.get("images") or []) if str(im).strip()]
                if not raw_imgs:
                    st["tactical_skipped_missing_image"] += 1
                    continue
                copied_imgs: list[str] = []
                first_sha = ""
                game_id = str(meta.get("game_id") or "strategy_video").strip() or "strategy_video"
                run_id = str(meta.get("run_id") or "video_batch").strip() or "video_batch"
                all_ok = True
                for im in raw_imgs:
                    found_p: Path | None = None
                    im_p = Path(im)
                    if im_p.is_file():
                        found_p = im_p
                    else:
                        for rt in candidate_roots:
                            cand = rt / im
                            if cand.is_file():
                                found_p = cand
                                break
                    if found_p is None:
                        all_ok = False
                        break
                    if not first_sha:
                        first_sha = hashlib.sha256(found_p.read_bytes()).hexdigest()
                    rel = _copy_verified_image(found_p, out_p, f"ds_{game_id}/{run_id[:36]}")
                    if rel is None:
                        all_ok = False
                        break
                    copied_imgs.append(rel)
                if not all_ok or not copied_imgs:
                    st["tactical_skipped_missing_image"] += 1
                    continue

                act_sig = json.dumps(act, sort_keys=True, ensure_ascii=False)
                dedup_k = (first_sha, act_sig)
                if dedup_k in seen_sft_keys:
                    st["tactical_skipped_dedup"] += 1
                    continue

                vp_raw = meta.get("image_size") or meta.get("viewport") or [960, 540]
                vp_tuple = (int(vp_raw[0]), int(vp_raw[1])) if isinstance(vp_raw, (list, tuple)) and len(vp_raw) == 2 else (960, 540)
                obs_hint = ""
                if "Visible Text" in usr_txt:
                    obs_hint = usr_txt.split("Visible Text", 1)[1][:220]
                deep_th = format_structured_deep_think(
                    raw_thought=raw_think,
                    rationale=str(rec.get("rationale") or ""),
                    action_brief=_format_action_brief(act),
                    mode="tactical",
                    obs_summary=obs_hint,
                    memory_summary="",
                    candidate_summary=f"Viewport {vp_tuple[0]}x{vp_tuple[1]}, op={op}",
                    cfg=c,
                )
                clean_rec = dict(rec)
                clean_rec.pop("decisionAudit", None)
                clean_notes, _ = sanitize_memory_notes_transient_refs(clean_rec.get("memoryNotes"))
                clean_rec["memoryNotes"] = clean_notes
                reply = f"<think>\n{deep_th}\n</think>\n{json.dumps(clean_rec, ensure_ascii=False, separators=(',', ':'))}"

                vr = validate_atomic_sft_reply(
                    reply,
                    expect_think=True,
                    min_think_chars=c.deep_think_min_chars,
                    max_think_chars=c.deep_think_max_chars,
                    strict_json=True,
                    forbid_transient_memory_refs=True,
                    prompt_mode="v3.2",
                    coord_space=str(meta.get("coord_space") or "pixel"),
                    viewport=vp_tuple,
                )
                if not vr.get("ok"):
                    st["tactical_skipped_validation"] += 1
                    continue

                new_meta = {
                    "stage": "atomic_v4_6_strategic_depth",
                    "source": "strategic_depth_augmenter",
                    "upstream_source": src,
                    "prompt_format_version": "v3.2",
                    "diagnostic_policy": "advisory_progress",
                    "category": "tier2_deep_tactical",
                    "subkind": "tactical_depth_dataset_sft",
                    "surface": str(meta.get("surface") or "mixed"),
                    "coord_space": str(meta.get("coord_space") or "pixel"),
                    "viewport": list(vp_tuple),
                    "image_size": list(vp_tuple),
                    "tier": "tier2_escalated",
                    "game_id": game_id,
                    "run_id": run_id,
                    "step_index": int(meta.get("step_index") or 1),
                    "think_chars": vr["think_chars"],
                    "has_ocr": bool(meta.get("has_ocr")),
                    "group_key": str(meta.get("group_key") or f"tact_ds:{game_id}:{run_id}"),
                }
                sample = _make_sample(
                    system_prompt=sys_txt,
                    user_text=usr_txt,
                    assistant_reply=reply,
                    images=copied_imgs,
                    meta=new_meta,
                )
                if not audit_atomic_sample_m2_6(sample).get("ok"):
                    st["tactical_skipped_validation"] += 1
                    continue

                if ds_sft_cnt < c.max_dataset_tactical_sft:
                    sft_samples.append(sample)
                    seen_sft_keys.add(dedup_k)
                    st["tactical_dataset_sft"] += 1
                    ds_sft_cnt += 1

                if ds_dpo_cnt < c.max_dataset_tactical_dpo:
                    dpo_k = (first_sha, "blind_hesitation_wait")
                    if dpo_k not in seen_dpo_keys:
                        rej_th, rej_rat = format_realistic_rejected_think(
                            rejected_kind="blind_hesitation_wait",
                            target_label="wait(2000ms)",
                            action_brief="wait 2000ms",
                            obs_summary=obs_hint[:180],
                            candidate_summary=f"Viewport {vp_tuple[0]}x{vp_tuple[1]}, active tactical frame",
                            cfg=c,
                        )
                        rej_dec = {
                            "mode": "act",
                            "action": {"op": "wait", "ms": 2000},
                            "goalStatus": "in_progress",
                            "rationale": rej_rat,
                            "memoryNotes": [],
                        }
                        rej_reply = f"<think>\n{rej_th}\n</think>\n{json.dumps(rej_dec, ensure_ascii=False, separators=(',', ':'))}"
                        dpo_row = {
                            "messages": sample["messages"],
                            "rejected_response": rej_reply,
                            "images": list(copied_imgs),
                            "dpo_meta": {
                                **new_meta,
                                "subkind": "tactical_blind_hesitation_wait_dpo",
                                "dpo_origin": f"dataset:{src}",
                                "rejected_kind": "blind_hesitation_wait",
                                "require_think_parity": True,
                            },
                        }
                        if audit_atomic_sample_m2_6(dpo_row).get("ok"):
                            dpo_pairs.append(dpo_row)
                            seen_dpo_keys.add(dpo_k)
                            st["tactical_dataset_dpo"] += 1
                            ds_dpo_cnt += 1

    return {"sft_samples": sft_samples, "dpo_pairs": dpo_pairs, "stats": st}


def _write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def build_strategic_depth_staging_bundle(
    *,
    out_dir: Path | str,
    v45_sft_paths: Sequence[Path | str] = (),
    v45_dpo_paths: Sequence[Path | str] = (),
    narrative_run_dirs: Sequence[Path | str] = (),
    tactical_run_dirs: Sequence[Path | str] = (),
    tactical_dataset_jsonl_paths: Sequence[Path | str] = (),
    tactical_dataset_image_roots: Sequence[Path | str] = (),
    cfg: StrategicDepthConfig | None = None,
) -> dict[str, Any]:
    """Run full F2 V4.6 Strategic Depth & Active Narrative Retrieval staging pipeline with 100% M2-6 gate."""
    c = cfg or StrategicDepthConfig()
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    v45_audit = audit_v45_dataset_balance(v45_sft_paths, v45_dpo_paths) if (v45_sft_paths or v45_dpo_paths) else {}
    narr_res = mine_narrative_retrieval_samples(narrative_run_dirs, out_p, cfg=c)
    tact_res = mine_tactical_depth_samples(
        live_run_dirs=tactical_run_dirs,
        dataset_jsonl_paths=tactical_dataset_jsonl_paths,
        dataset_image_roots=tactical_dataset_image_roots,
        out_dir=out_p,
        cfg=c,
    )

    # Hard final M2-6 gate over every emitted row
    def _filter_m26(rows: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
        kept: list[dict[str, Any]] = []
        failed = 0
        for r in rows:
            if audit_atomic_sample_m2_6(r).get("ok"):
                kept.append(r)
            else:
                failed += 1
        return kept, failed

    narr_sft, f1 = _filter_m26(narr_res["sft_samples"])
    narr_dpo, f2 = _filter_m26(narr_res["dpo_pairs"])
    tact_sft, f3 = _filter_m26(tact_res["sft_samples"])
    tact_dpo, f4 = _filter_m26(tact_res["dpo_pairs"])

    sft_all = [*narr_sft, *tact_sft]
    dpo_all = [*narr_dpo, *tact_dpo]

    think_lens_sft = [int((r.get("sash_meta") or {}).get("think_chars") or 0) for r in sft_all]
    think_lens_dpo = [int((r.get("dpo_meta") or {}).get("think_chars") or 0) for r in dpo_all]

    p_narr_sft = out_p / "narrative_retrieval_sft.jsonl"
    p_narr_dpo = out_p / "narrative_retrieval_dpo.jsonl"
    p_tact_sft = out_p / "tactical_depth_sft.jsonl"
    p_tact_dpo = out_p / "tactical_depth_dpo.jsonl"
    p_sft_all = out_p / "sft_all.jsonl"
    p_dpo_all = out_p / "dpo_all.jsonl"
    p_v45_audit = out_p / "v45_balance_audit.json"
    p_report = out_p / "strategic_depth_audit_report.json"

    _write_jsonl(p_narr_sft, narr_sft)
    _write_jsonl(p_narr_dpo, narr_dpo)
    _write_jsonl(p_tact_sft, tact_sft)
    _write_jsonl(p_tact_dpo, tact_dpo)
    _write_jsonl(p_sft_all, sft_all)
    _write_jsonl(p_dpo_all, dpo_all)
    if v45_audit:
        p_v45_audit.write_text(json.dumps(v45_audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    total_emitted = len(sft_all) + len(dpo_all)
    total_m26_fail = f1 + f2 + f3 + f4

    report = {
        "schemaVersion": "v4_6_strategic_depth_staging.v1",
        "out_dir": str(out_p),
        "config": asdict(c),
        "totals": {
            "narrative_retrieval_sft": len(narr_sft),
            "narrative_retrieval_dpo": len(narr_dpo),
            "tactical_depth_sft": len(tact_sft),
            "tactical_depth_dpo": len(tact_dpo),
            "sft_all": len(sft_all),
            "dpo_all": len(dpo_all),
            "m2_6_pass": total_emitted,
            "m2_6_dropped_post_filter": total_m26_fail,
            "m2_6_emitted_pass_rate": 1.0 if total_emitted > 0 else 1.0,
        },
        "sft_by_subkind": dict(Counter(str((r.get("sash_meta") or {}).get("subkind") or "unknown") for r in sft_all)),
        "dpo_by_subkind": dict(Counter(str((r.get("dpo_meta") or {}).get("subkind") or "unknown") for r in dpo_all)),
        "sft_by_game": dict(Counter(str((r.get("sash_meta") or {}).get("game_id") or "unknown") for r in sft_all)),
        "dpo_by_game": dict(Counter(str((r.get("dpo_meta") or {}).get("game_id") or "unknown") for r in dpo_all)),
        "think_chars_emitted": {
            "sft_all": _summarize_lengths(think_lens_sft),
            "dpo_chosen": _summarize_lengths(think_lens_dpo),
        },
        "mining_stats": {
            "narrative": narr_res["stats"],
            "tactical": tact_res["stats"],
        },
        "v45_audit_summary": (
            {
                "total_sft": v45_audit.get("total_sft"),
                "total_dpo": v45_audit.get("total_dpo"),
                "memory_search_narrative": v45_audit.get("memory_search_narrative"),
                "tier2_think_chars": (v45_audit.get("think_chars") or {}).get("tier2_all"),
                "diagnosed_gaps": v45_audit.get("diagnosed_gaps"),
            }
            if v45_audit
            else None
        ),
        "outputs": {
            "narrative_retrieval_sft": str(p_narr_sft),
            "narrative_retrieval_dpo": str(p_narr_dpo),
            "tactical_depth_sft": str(p_tact_sft),
            "tactical_depth_dpo": str(p_tact_dpo),
            "sft_all": str(p_sft_all),
            "dpo_all": str(p_dpo_all),
            "v45_balance_audit": str(p_v45_audit) if v45_audit else None,
            "audit_report": str(p_report),
        },
    }
    p_report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def _cli_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build V4.6 Strategic Depth & Active Narrative Retrieval staging bundle.")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--config-json", default=None, help="Optional JSON config file overriding StrategicDepthConfig.")
    parser.add_argument("--v45-sft", action="append", default=[])
    parser.add_argument("--v45-dpo", action="append", default=[])
    parser.add_argument("--narrative-run-dir", action="append", default=[])
    parser.add_argument("--tactical-run-dir", action="append", default=[])
    parser.add_argument("--tactical-dataset-jsonl", action="append", default=[])
    parser.add_argument("--tactical-dataset-image-root", action="append", default=[])
    args = parser.parse_args(list(argv) if argv is not None else None)

    cfg = StrategicDepthConfig()
    if args.config_json:
        cfg = StrategicDepthConfig.from_dict(json.loads(Path(args.config_json).read_text(encoding="utf-8")))

    rep = build_strategic_depth_staging_bundle(
        out_dir=args.out_dir,
        v45_sft_paths=args.v45_sft,
        v45_dpo_paths=args.v45_dpo,
        narrative_run_dirs=args.narrative_run_dir,
        tactical_run_dirs=args.tactical_run_dir,
        tactical_dataset_jsonl_paths=args.tactical_dataset_jsonl,
        tactical_dataset_image_roots=args.tactical_dataset_image_root,
        cfg=cfg,
    )
    print(json.dumps(rep["totals"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
