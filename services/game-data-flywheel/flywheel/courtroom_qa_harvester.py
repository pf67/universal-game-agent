"""V4.7 Long-Horizon Narrative Memory QA Benchmark & v3.2 Trajectory Harvester (I2 = 0).

Pure-CPU, game-agnostic pipeline for multi-phase interactive narrative & deduction runs:
1. Parses deduplicated active-worldline dialogue/panel timelines, dynamic entity dictionaries,
   and episodic beats from `sft_raw_turns.jsonl` (strictly read-only on trace directories).
2. Generates >= 60 deterministic, zero-stem-leakage cross-horizon QA items with exact
   `ground_truth_step_range` and verbatim `evidence_substring`.
3. Implements a Python `M4-2`-aligned 3-way hybrid CJK + character-Bigram + dynamic-entity
   BM25 retriever with same-scene `±2` micro-context window expansion and runs a fair A/B
   evaluation against a naive 15-step recency sliding-window baseline.
4. Harvests zero-illegal-loop advancing turns (multi-choice deduction breakthroughs, clean
   one-shot modal/panel dismissals, and high-novelty progression turns) into `v3.2` SFT and
   heading-symmetric Tier-2 DPO candidates strictly gated by `M2-6`, `hdr_mm == 0`,
   `think_mm == 0`, and mandatory physical `sample_id`.

Domain Purity (`I2 = 0`): Zero hardcoded game titles, character names, place names, or
item proper nouns anywhere in this module.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from flywheel.eval.narrative_memory_qa import (
    _parse_kv_attrs,
    _select_active_worldline_turns,
)
from flywheel.exporter.atomic_sft_packer import (
    _THINK_RE,
    _make_sample,
    audit_atomic_sample_m2_6,
    compress_concise_think,
    sanitize_memory_notes_transient_refs,
    validate_atomic_sft_reply,
)
from flywheel.exporter.meta_recovery_pipeline import (
    _extract_action_dict,
    _render_turn_v32_context,
    extract_turn_action_signature,
)
from flywheel.exporter.v46_bundle_assembler import (
    _ensure_canonical_sample_id,
    check_tier_category_think_conflict,
)

# ---------------------------------------------------------------------------
# Generic structural patterns (strictly domain-agnostic, zero proper nouns)
# ---------------------------------------------------------------------------

_NUMERIC_OR_TIME_RE = re.compile(r"\d+(?:[:./-]\d+)+|\b\d{2,}\b")
_HAN_RUN_RE = re.compile(r"[\u3400-\u9FFF]{2,}")
_LATIN_OR_DIGIT_WORD_RE = re.compile(r"[a-z0-9]+(?:[_'-][a-z0-9]+)*", re.I)
_NUMBERED_HEADING_RE = re.compile(r"^\s*([1-9]\)\s*[^:\n]{2,48}:)", re.M)

_GENERIC_MENU_CHROME_MARKERS = (
    "保存档案",
    "读取档案",
    "日志回放",
    "游戏设置",
    "按键提示",
    "返回标题",
    "继续游戏",
    "新游戏",
    "章节选择",
    "退出游戏",
    "按下任意键",
    "press any key",
    "save game",
    "load game",
    "main menu",
    "settings",
)

_GENERIC_CLOSE_CUE_TOKENS = (
    "关闭",
    "退出",
    "返回",
    "取消",
    "close",
    "dismiss",
    "back",
    "cancel",
    "×",
)

_GENERIC_PANEL_EXHAUSTED_MARKERS = (
    "1/1",
    "点击以查看详情",
    "点击查看详情",
    "已查看",
    "全部",
)

_GENERIC_EXPLICIT_SPEAKER_COLON_RE = re.compile(
    r"^([\u4e00-\u9fffA-Za-z0-9_·？?]{2,12})\s*[：:]\s*(.+)$"
)
_GENERIC_SPACE_SPEAKER_RE = re.compile(
    r"^([\u4e00-\u9fff]{2,4}|[A-Za-z][A-Za-z0-9_]{2,11}|[？?]{2,3})\s+(.{4,})$"
)
_GENERIC_ENTITY_LINE_RE = re.compile(
    r"([A-Za-z0-9_\-\u4e00-\u9fff]+)\[([a-zA-Z_]+)\]\{([^}]*)\}"
)
_GENERIC_BEAT_RE = re.compile(
    r"(beat-[A-Za-z0-9_-]+)\(s(\d+)\)\s*:\s*([^|]+)"
)
_GENERIC_BRACKET_TERM_RE = re.compile(r"[【《「“\"]([^】》」”\"\n]{2,18})[】》」”\"]")
_GENERIC_TIME_OR_DATE_RE = re.compile(
    r"(?:\d{1,2}月\d{1,2}日(?:\s*\d{1,2}:\d{2})?(?:到\s*\d{1,2}:\d{2})?|\d{1,2}:\d{2}(?:到\s*\d{1,2}:\d{2})?|\d{4}年(?:\d{1,2}月)?|\d{1,3}岁)"
)
_GENERIC_CODE_ID_RE = re.compile(r"\b[A-Z]?\d{6,}\b|\b[A-Z0-9]{8,}\b")
_GENERIC_PLACE_SUFFIX_RE = re.compile(
    r"((?:(?![你我他她它是的把在有会不了这那个吗呢啊呀哦嗯都就也还被让给对从到和与为叫取])[\u4e00-\u9fff]){2,6}"
    r"(?:小区|法院|法庭|事务所|候审室|大楼|医院|公园|码头|学院|广场|街道|旅馆|商店|教堂|监狱|警局|公寓|庄园|中心|基地|车站|港口)|\b(?:LOC|SITE|ZONE)_[A-Z0-9_]{2,20}\b)"
)
_GENERIC_CONTRAST_OR_DEDUCTION_MARKERS = (
    "不对",
    "并非",
    "不是",
    "怎么会",
    "莫非",
    "居然",
    "竟然",
    "其实",
    "但是",
    "然而",
    "明明",
    "因为",
    "所以",
    "解释了",
    "名字就是",
    "原来",
    "没错",
    "确实",
    "推测",
    "死因",
    "符合",
    "涉嫌",
    "委托",
    "逮捕",
)

_GENERIC_PLACE_MODIFIER_PREFIXES = (
    "案发",
    "这个",
    "那个",
    "这种",
    "那种",
    "某个",
    "其他",
    "所有",
    "附近",
    "当前",
    "本案",
    "什么",
    "哪座",
    "哪个",
    "一座",
    "高档",
    "中式",
    "传说",
    "这里",
    "那里",
    "你的",
    "我的",
)

_GENERIC_PANEL_CHROME_STRIP_RE = re.compile(
    r"(?:保存档案|读取档案|日志回放|游戏设置|按键提示|返回标题|点击以?查看详情|1/1|菜单|人证|物证)",
)

_GENERIC_CJK_STOPWORDS = frozenset(
    {
        "我们",
        "你们",
        "他们",
        "她们",
        "这个",
        "那个",
        "这里",
        "那里",
        "什么",
        "怎么",
        "可以",
        "已经",
        "应该",
        "如果",
        "就是",
        "因为",
        "所以",
        "虽然",
        "但是",
        "然后",
        "现在",
        "刚刚",
        "一下",
        "一个",
        "没有",
        "不是",
        "还是",
        "好像",
        "这么",
        "那么",
        "这样",
        "那样",
        "点击",
        "查看",
        "详情",
        "对话",
        "剧情",
        "界面",
        "进行",
        "继续",
    }
)


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TimelineEntry:
    index: int
    step_index: int
    run_id: str
    scenario_id: str
    scene_key: str
    phase: str
    fine_phase: str
    region: str
    speaker: str
    text: str
    raw_text: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "step_index": self.step_index,
            "run_id": self.run_id,
            "scenario_id": self.scenario_id,
            "scene_key": self.scene_key,
            "phase": self.phase,
            "fine_phase": self.fine_phase,
            "region": self.region,
            "speaker": self.speaker,
            "text": self.text,
        }


@dataclass(frozen=True)
class EpisodicBeatEntry:
    beat_id: str
    step_index: int
    scene_key: str
    summary: str


@dataclass(frozen=True)
class NarrativeTimeline:
    run_id: str
    run_dir: str
    scenario_id: str
    session_id: str
    game_id: str
    total_steps: int
    entries: list[TimelineEntry]
    beats: list[EpisodicBeatEntry]
    entity_phrases: list[str]
    entities_meta: dict[str, dict[str, Any]]
    tracked_facts: list[dict[str, Any]]
    phase_counts: dict[str, int] = field(default_factory=dict)
    fine_phase_counts: dict[str, int] = field(default_factory=dict)
    raw_turns_snapshot: tuple[dict[str, Any], ...] = field(default=(), repr=False)
    restore_events_snapshot: tuple[dict[str, Any], ...] = field(default=(), repr=False)
    all_scenarios_snapshot: tuple[
        tuple[str, str, tuple[dict[str, Any], ...], tuple[dict[str, Any], ...]],
        ...,
    ] = field(default=(), repr=False)
    scenario_explicit: bool = False


@dataclass(frozen=True)
class LongHorizonQAItem:
    question_id: str
    category: str
    phase: str
    fine_phase: str
    question: str
    retrieval_query: str
    expected_answers: list[str]
    evidence_substring: str
    ground_truth_step_range: list[int]
    ground_truth_line_indices: list[int]
    eval_at_step: int
    source_speaker: str = ""
    source_region: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "question_id": self.question_id,
            "category": self.category,
            "phase": self.phase,
            "fine_phase": self.fine_phase,
            "question": self.question,
            "retrieval_query": self.retrieval_query,
            "expected_answers": list(self.expected_answers),
            "evidence_substring": self.evidence_substring,
            "ground_truth_step_range": list(self.ground_truth_step_range),
            "ground_truth_line_indices": list(self.ground_truth_line_indices),
            "eval_at_step": int(self.eval_at_step),
            "source_speaker": self.source_speaker,
            "source_region": self.source_region,
        }


# ---------------------------------------------------------------------------
# Helpers: normalization, phase assignment, noise filtering
# ---------------------------------------------------------------------------


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _compact_cjk_spaces(text: str) -> str:
    """Remove spurious single-space OCR gaps between adjacent CJK characters."""
    s = _norm_ws(text)
    return re.sub(r"([\u3400-\u9FFF])\s+(?=[\u3400-\u9FFF])", r"\1", s)


def _is_ui_chrome_noise(text: str) -> bool:
    s = _norm_ws(text)
    if len(s) < 6:
        return True
    low = s.lower()
    chrome_hits = sum(1 for m in _GENERIC_MENU_CHROME_MARKERS if m in low)
    if chrome_hits >= 2:
        return True
    if chrome_hits == 1 and len(s) <= 28:
        return True
    # Reject lines that are almost purely punctuation / digits / version tags
    han_or_alpha = re.findall(r"[\u4e00-\u9fffA-Za-z]", s)
    if len(han_or_alpha) < 4:
        return True
    if re.search(r"\bv\d+\.\d+(?:\.\d+)?", low) and len(s) <= 60:
        return True
    return False


def _assign_phases(step_index: int, total_steps: int) -> tuple[str, str]:
    """Assign generic `(macro_phase, fine_phase)` labels aligned to multi-act trajectories."""
    s = max(1, int(step_index))
    tot = max(1, int(total_steps))
    if tot >= 260:
        # 4-act long-horizon profile: s1..180 | s181..219 | s220..250 | s251..tot
        if s <= 180:
            return "early_investigation", "early_investigation"
        if s <= 219:
            return "pre_trial", "pre_trial"
        if s <= 250:
            return "courtroom_cross_exam", "courtroom_reasoning"
        return "courtroom_cross_exam", "courtroom_evidence_presentation"
    # Proportional 4-act fallback for shorter runs / unit tests
    p1 = max(1, int(round(tot * 0.50)))
    p2 = max(p1 + 1, int(round(tot * 0.65)))
    p3 = max(p2 + 1, int(round(tot * 0.80)))
    if s <= p1:
        return "early_investigation", "early_investigation"
    if s <= p2:
        return "pre_trial", "pre_trial"
    if s <= p3:
        return "courtroom_cross_exam", "courtroom_reasoning"
    return "courtroom_cross_exam", "courtroom_evidence_presentation"


def _extract_restored_from_step(turn: dict[str, Any]) -> int | None:
    mr = turn.get("metaReflection") if isinstance(turn.get("metaReflection"), dict) else {}
    for raw_v in (
        turn.get("restoredFromStep"),
        turn.get("checkpointRestoredFromStep"),
        mr.get("restoredFromStep"),
        mr.get("checkpointRestoredFromStep"),
    ):
        if isinstance(raw_v, int) and not isinstance(raw_v, bool) and raw_v > 0:
            return raw_v
    return None


def _prune_same_epoch_restored_turns(
    active_turns: Sequence[dict[str, Any]],
    *,
    restore_events_by_step: dict[tuple[int | None, int], int] | None = None,
) -> list[dict[str, Any]]:
    """Prune abandoned turns rolled back via `restoredFromStep` even when `timelineEpoch` stays constant and `stepIndex` increases (`P1-4`)."""
    kept: list[dict[str, Any]] = []
    ev_map = restore_events_by_step or {}
    for t in active_turns:
        if not isinstance(t, dict):
            continue
        cur_step = int(t.get("stepIndex") or 0)
        mr = t.get("metaReflection") if isinstance(t.get("metaReflection"), dict) else {}
        cur_ep = t.get("timelineEpoch") if type(t.get("timelineEpoch")) is int else (
            mr.get("timelineEpoch") if type(mr.get("timelineEpoch")) is int else None
        )
        restored_step = _extract_restored_from_step(t)
        if restored_step is None and cur_step > 0:
            restored_step = ev_map.get((cur_ep, cur_step)) or ev_map.get((None, cur_step))
        if isinstance(restored_step, int) and not isinstance(restored_step, bool) and restored_step > 0:
            # Drop all previously kept turns whose `stepIndex > restored_step` (works identically across same-epoch & multi-hop rollbacks!)
            kept = [x for x in kept if int(x.get("stepIndex") or 0) <= restored_step]
        kept.append(t)
    return kept


def _read_raw_restore_events(root: Path, sc_dir: Path) -> list[dict[str, Any]]:
    """Read raw `meta-recovery-events.jsonl` records (unfiltered by session/step for causal snapshot preservation)."""
    records: list[dict[str, Any]] = []
    for cand in (sc_dir / "meta-recovery-events.jsonl", root / "meta-recovery-events.jsonl"):
        if not cand.is_file():
            continue
        for ln in cand.read_text(encoding="utf-8", errors="replace").splitlines():
            if not ln.strip():
                continue
            try:
                ev = json.loads(ln)
            except ValueError:
                continue
            if isinstance(ev, dict):
                records.append(ev)
    return records


def _build_restore_events_map(
    raw_events: Sequence[dict[str, Any]],
    session_id: str,
    *,
    max_step: int | None = None,
) -> dict[tuple[int | None, int], int]:
    """Filter raw restore events by `session_id` and `<= max_step` into `(epoch, step) -> restoredFromStep` map."""
    out: dict[tuple[int | None, int], int] = {}
    for ev in raw_events:
        if not isinstance(ev, dict):
            continue
        ev_sid = str(ev.get("sessionId") or "").strip()
        if ev_sid and ev_sid != session_id:
            continue
        r_step = ev.get("restoredFromStep")
        at_step = ev.get("appliedStepIndex") or ev.get("stepIndex") or ev.get("appliedStep")
        ev_ep = ev.get("timelineEpoch") if type(ev.get("timelineEpoch")) is int else None
        if (
            isinstance(r_step, int)
            and not isinstance(r_step, bool)
            and r_step > 0
            and isinstance(at_step, int)
            and not isinstance(at_step, bool)
            and at_step > 0
        ):
            if max_step is not None and at_step > int(max_step):
                continue
            k = (ev_ep, at_step)
            out[k] = min(out[k], r_step) if k in out else r_step
    return out


def _load_restore_events_for_session(
    root: Path,
    sc_dir: Path,
    session_id: str,
    *,
    max_step: int | None = None,
) -> dict[tuple[int | None, int], int]:
    """Read optional `meta-recovery-events.jsonl` restore markers matching `session_id` (capped at `<= max_step` when set)."""
    return _build_restore_events_map(_read_raw_restore_events(root, sc_dir), session_id, max_step=max_step)


def _read_causal_raw_turns_file(path: Path, step_cap: int | None) -> list[dict[str, Any]]:
    """Read raw turns from `sft_raw_turns.jsonl`, filtering `stepIndex <= step_cap` BEFORE scenario selection or parsing (`P1-3`)."""
    rows: list[dict[str, Any]] = []
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not ln.strip():
            continue
        try:
            obj = json.loads(ln)
        except ValueError:
            continue
        if isinstance(obj, dict):
            if step_cap is not None and int(obj.get("stepIndex") or 0) > step_cap:
                continue
            rows.append(obj)
    return rows


def _filter_raw_restore_events(
    raw_events: Sequence[dict[str, Any]],
    step_cap: int | None,
) -> list[dict[str, Any]]:
    if step_cap is None:
        return [ev for ev in raw_events if isinstance(ev, dict)]
    return [
        ev
        for ev in raw_events
        if isinstance(ev, dict)
        and int(ev.get("appliedStepIndex") or ev.get("stepIndex") or ev.get("appliedStep") or 0) <= step_cap
    ]


def _load_raw_turns_and_restore_events(
    run_dir: Path | str,
    *,
    scenario_id: str | None = None,
    max_step: int | None = None,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    Path,
    str,
    tuple[tuple[str, str, tuple[dict[str, Any], ...], tuple[dict[str, Any], ...]], ...],
]:
    """Select scenario using strictly `<= max_step` turn counts (`P1-3`) and return raw turns, restore events, and all-scenario snapshots."""
    root = Path(run_dir)
    if not root.exists():
        raise FileNotFoundError(f"Run directory does not exist: {root}")
    candidates: list[Path] = []
    if (root / "sft_raw_turns.jsonl").is_file():
        candidates.append(root / "sft_raw_turns.jsonl")
    else:
        candidates.extend(sorted(root.glob("*/sft_raw_turns.jsonl")))
    if not candidates:
        raise FileNotFoundError(f"No sft_raw_turns.jsonl found under: {root}")

    step_cap = int(max_step) if max_step is not None else None
    if step_cap is not None and step_cap < 0:
        raise ValueError(f"max_step must be >= 0, got {step_cap}")

    # Capture causal-filtered raw snapshots for ALL candidate scenarios so later `eval_at_step` slicing re-ranks identically in memory!
    loaded_all: list[tuple[Path, str, list[dict[str, Any]], list[dict[str, Any]]]] = []
    for p in candidates:
        p_turns = _read_causal_raw_turns_file(p, step_cap)
        p_restores = _filter_raw_restore_events(_read_raw_restore_events(root, p.parent), step_cap)
        loaded_all.append((p, p.parent.name, p_turns, p_restores))

    all_scenarios_snapshot = tuple(
        (sc_name, p.as_posix(), tuple(p_turns), tuple(p_restores))
        for p, sc_name, p_turns, p_restores in loaded_all
    )

    chosen_entry: tuple[Path, str, list[dict[str, Any]], list[dict[str, Any]]] | None = None
    if scenario_id:
        for item in loaded_all:
            if item[1] == scenario_id:
                chosen_entry = item
                break
    if chosen_entry is None:
        # P1-3: Rank candidate scenarios STRICTLY by `stepIndex <= max_step` count so future steps NEVER alter scenario choice!
        chosen_entry = max(loaded_all, key=lambda item: (len(item[2]), item[0].as_posix()))

    selected, sc_id, raw_turns, raw_restore_events = chosen_entry
    sc_dir = selected.parent
    return raw_turns, raw_restore_events, sc_dir, sc_id, all_scenarios_snapshot


def _resolve_active_turns_from_raw(
    raw_turns: Sequence[dict[str, Any]],
    *,
    default_session: str,
    restore_events: Sequence[dict[str, Any]] = (),
    max_step: int | None = None,
) -> tuple[list[dict[str, Any]], str, str, list[dict[str, Any]]]:
    step_cap = int(max_step) if max_step is not None else None
    filtered_raw = [
        t
        for t in raw_turns
        if isinstance(t, dict) and (step_cap is None or int(t.get("stepIndex") or 0) <= step_cap)
    ]
    active_turns, active_sid, _ = _select_active_worldline_turns(
        filtered_raw,
        default_session=default_session,
    )
    restore_ev_map = _build_restore_events_map(restore_events, active_sid, max_step=step_cap)
    active_turns = _prune_same_epoch_restored_turns(active_turns, restore_events_by_step=restore_ev_map)
    if step_cap is not None:
        active_turns = [t for t in active_turns if int(t.get("stepIndex") or 0) <= step_cap]
    game_id = "unknown"
    for t in active_turns:
        gid = str(t.get("gameId") or "").strip()
        if gid:
            game_id = gid
            break
    return active_turns, active_sid, game_id, filtered_raw


def _load_active_raw_turns(
    run_dir: Path | str,
    *,
    scenario_id: str | None = None,
    max_step: int | None = None,
) -> tuple[list[dict[str, Any]], Path, str, str, str]:
    root = Path(run_dir)
    raw_turns, raw_restore_events, sc_dir, sc_id, _ = _load_raw_turns_and_restore_events(
        root,
        scenario_id=scenario_id,
        max_step=max_step,
    )
    active_turns, active_sid, game_id, _ = _resolve_active_turns_from_raw(
        raw_turns,
        default_session=f"{root.name}:{sc_id}",
        restore_events=raw_restore_events,
        max_step=max_step,
    )
    return active_turns, sc_dir, sc_id, active_sid, game_id


def _parse_wm_entities_facts_beats(turns: Sequence[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], list[EpisodicBeatEntry]]:
    """Dynamically extract `[Entities]`, `Tracked Memory Facts`, and `[Episodic Beats]` from `workingMemoryDigest`."""
    entities: dict[str, dict[str, Any]] = {}
    facts_by_key: dict[str, dict[str, Any]] = {}
    beats_by_id: dict[str, EpisodicBeatEntry] = {}

    for t in turns:
        step_idx = int(t.get("stepIndex") or 0)
        wm = str(t.get("workingMemoryDigest") or "")
        if not wm:
            continue
        in_facts = False
        for raw_ln in wm.splitlines():
            st = raw_ln.strip()
            if not st:
                continue
            if st == "Tracked Memory Facts:":
                in_facts = True
                continue
            if st.startswith("[") or (raw_ln and not raw_ln[0].isspace() and st.endswith(":")):
                in_facts = False

            if in_facts and st.startswith("- "):
                body = st[2:].strip()
                m_f = re.match(r"^(?:\(([^)]+)\)\s*)?([^:：]{1,64})[:：]\s*(.+)$", body)
                if m_f:
                    scope = m_f.group(1) or "general"
                    fkey = m_f.group(2).strip()
                    fval = _compact_cjk_spaces(m_f.group(3))
                    if fkey and len(fval) >= 4:
                        prev = facts_by_key.get(fkey)
                        if prev is None:
                            facts_by_key[fkey] = {
                                "key": fkey,
                                "scope": scope,
                                "fact": fval,
                                "first_step": step_idx,
                                "last_step": step_idx,
                            }
                        else:
                            prev["fact"] = fval
                            prev["last_step"] = max(int(prev["last_step"]), step_idx)

            if st.startswith("[Entities]:"):
                payload = st[len("[Entities]:") :].strip()
                for part in payload.split(" | "):
                    m_e = _GENERIC_ENTITY_LINE_RE.search(part.strip())
                    if not m_e:
                        continue
                    ent_key = m_e.group(1).strip()
                    ent_kind = m_e.group(2).strip().lower()
                    attrs = _parse_kv_attrs(m_e.group(3))
                    # Derive human label from `name` attr or suffix after `character_`/`location_`/`item_`
                    label = str(attrs.get("name") or "").strip()
                    if not label:
                        label = re.sub(r"^(?:character|location|item|evidence|entity|place)_", "", ent_key, flags=re.I).strip()
                    if not label or label.lower().startswith("domscope_"):
                        continue
                    rec = entities.setdefault(
                        ent_key,
                        {
                            "entity_key": ent_key,
                            "kind": ent_kind,
                            "label": label,
                            "attrs": {},
                            "first_step": step_idx,
                            "last_step": step_idx,
                        },
                    )
                    rec["attrs"].update(attrs)
                    rec["last_step"] = max(int(rec["last_step"]), step_idx)

            if st.startswith("[Episodic Beats]:"):
                payload = st[len("[Episodic Beats]:") :].strip()
                for part in payload.split(" | "):
                    m_b = _GENERIC_BEAT_RE.search(part.strip())
                    if not m_b:
                        continue
                    bid = m_b.group(1).strip()
                    bstep = int(m_b.group(2))
                    bsum = _compact_cjk_spaces(m_b.group(3))
                    if len(bsum) >= 8:
                        beats_by_id[bid] = EpisodicBeatEntry(
                            beat_id=bid,
                            step_index=bstep,
                            scene_key="",
                            summary=bsum,
                        )

    beats = sorted(beats_by_id.values(), key=lambda b: (b.step_index, b.beat_id))
    facts = sorted(facts_by_key.values(), key=lambda f: (int(f["first_step"]), str(f["key"])))
    return entities, facts, beats


def _detect_repeated_trailing_badges(raw_dialog_texts: Sequence[str]) -> set[str]:
    """Dynamically detect OCR HUD role badges bled onto the end of many dialog lines (`I2 = 0`)."""
    tail_counts: Counter[str] = Counter()
    for txt in raw_dialog_texts:
        s = _norm_ws(txt)
        parts = s.rsplit(" ", 1)
        if len(parts) == 2 and len(parts[0]) >= 6:
            tail = parts[1].strip()
            if re.fullmatch(r"[\u4e00-\u9fff]{2,4}", tail):
                tail_counts[tail] += 1
    return {tok for tok, cnt in tail_counts.items() if cnt >= 5}


def _strip_trailing_badges(text: str, badges: set[str]) -> str:
    s = _norm_ws(text)
    if not badges:
        return s
    changed = True
    while changed:
        changed = False
        parts = s.rsplit(" ", 1)
        if len(parts) == 2 and parts[1].strip() in badges and len(parts[0].strip()) >= 4:
            s = parts[0].strip()
            changed = True
    return s


def _split_speaker_and_utterance(
    text: str,
    *,
    region: str,
    known_speaker_labels: set[str],
    repeated_leading_tokens: set[str],
) -> tuple[str, str]:
    """Generically separate speaker prefix from utterance body without hardcoded names."""
    s = _norm_ws(text)
    m_colon = _GENERIC_EXPLICIT_SPEAKER_COLON_RE.match(s)
    if m_colon:
        cand = m_colon.group(1).strip()
        body = _compact_cjk_spaces(m_colon.group(2))
        if len(body) >= 4:
            return ("" if set(cand) <= {"？", "?"} else cand), body

    if region == "bottom_dialog":
        m_sp = _GENERIC_SPACE_SPEAKER_RE.match(s)
        if m_sp:
            cand = m_sp.group(1).strip()
            body = _compact_cjk_spaces(m_sp.group(2))
            if set(cand) <= {"？", "?"}:
                return "", body
            if (
                cand in known_speaker_labels
                or cand in repeated_leading_tokens
                or (2 <= len(cand) <= 3 and len(body) >= 6)
            ):
                return cand, body

    return "", _compact_cjk_spaces(s)


def _text_similarity_dedup_key(text: str) -> str:
    return re.sub(r"[\s\W_]+", "", str(text or "").lower())


def _is_near_duplicate(norm_a: str, norm_b: str) -> bool:
    if not norm_a or not norm_b:
        return False
    if norm_a == norm_b:
        return True
    shorter, longer = (norm_a, norm_b) if len(norm_a) <= len(norm_b) else (norm_b, norm_a)
    if len(shorter) >= 8 and shorter in longer and (len(shorter) / max(1, len(longer))) >= 0.72:
        return True
    if len(shorter) >= 10:
        bg_a = {norm_a[i : i + 2] for i in range(len(norm_a) - 1)}
        bg_b = {norm_b[i : i + 2] for i in range(len(norm_b) - 1)}
        if bg_a and bg_b:
            jacc = len(bg_a & bg_b) / len(bg_a | bg_b)
            if jacc >= 0.78:
                return True
    return False


# ---------------------------------------------------------------------------
# Component 1: Multi-phase narrative timeline parser
# ---------------------------------------------------------------------------


def _build_narrative_timeline_from_raw_turns(
    raw_turns: Sequence[dict[str, Any]],
    *,
    run_id: str,
    run_dir: str,
    scenario_id: str,
    restore_events: Sequence[dict[str, Any]] = (),
    all_scenarios_snapshot: tuple[
        tuple[str, str, tuple[dict[str, Any], ...], tuple[dict[str, Any], ...]],
        ...,
    ] = (),
    scenario_explicit: bool = False,
    max_step: int | None = None,
) -> NarrativeTimeline:
    """Build a strictly causal `NarrativeTimeline` directly from raw turns (shared by disk and in-memory prefix slicing, `P1-3`)."""
    step_cap = int(max_step) if max_step is not None else None
    if step_cap is not None and step_cap < 0:
        raise ValueError(f"max_step must be >= 0, got {step_cap}")
    turns, session_id, game_id, filtered_raw = _resolve_active_turns_from_raw(
        raw_turns,
        default_session=f"{run_id}:{scenario_id}",
        restore_events=restore_events,
        max_step=step_cap,
    )
    filtered_restore_events = tuple(_filter_raw_restore_events(restore_events, step_cap))
    filtered_all_scenarios = tuple(
        (
            sc_name,
            sort_key,
            tuple(
                t
                for t in sc_turns
                if isinstance(t, dict) and (step_cap is None or int(t.get("stepIndex") or 0) <= step_cap)
            ),
            tuple(_filter_raw_restore_events(sc_restores, step_cap)),
        )
        for sc_name, sort_key, sc_turns, sc_restores in all_scenarios_snapshot
    )
    total_steps = max((int(t.get("stepIndex") or 0) for t in turns), default=len(turns))
    entities_meta, tracked_facts, raw_beats = _parse_wm_entities_facts_beats(turns)

    # Collect raw dialog lines first to detect dynamic OCR HUD badges & recurring speaker prefixes (`I2 = 0`)
    raw_bottom_dialogs: list[str] = []
    leading_token_counts: Counter[str] = Counter()
    for t in turns:
        obs = t.get("observationBefore") or {}
        for blk in obs.get("visibleTextBlocks") or ():
            if not isinstance(blk, dict):
                continue
            reg = str(blk.get("region") or "").strip()
            txt = _norm_ws(str(blk.get("text") or ""))
            if reg == "bottom_dialog" and txt:
                raw_bottom_dialogs.append(txt)
                m_sp = _GENERIC_SPACE_SPEAKER_RE.match(txt)
                if m_sp:
                    tok = m_sp.group(1).strip()
                    if not (set(tok) <= {"？", "?"}):
                        leading_token_counts[tok] += 1

    trailing_badges = _detect_repeated_trailing_badges(raw_bottom_dialogs)
    known_speaker_labels = {
        str(rec.get("label") or "").strip()
        for rec in entities_meta.values()
        if str(rec.get("kind") or "") == "character" and str(rec.get("label") or "").strip()
    }
    repeated_leading_tokens = {tok for tok, cnt in leading_token_counts.items() if cnt >= 2}

    entries: list[TimelineEntry] = []
    recent_norms_by_region: dict[str, list[str]] = defaultdict(list)
    global_seen_norms: set[str] = set()

    for t in turns:
        step_idx = int(t.get("stepIndex") or 0)
        if step_idx <= 0:
            continue
        macro_phase, fine_phase = _assign_phases(step_idx, total_steps)
        obs = t.get("observationBefore") or {}
        blocks = obs.get("visibleTextBlocks") or ()
        # Prioritize `bottom_dialog`, then informative `center_stage` & `top_hud` evidence panels
        ordered_blocks: list[tuple[str, str]] = []
        region_priority = {"bottom_dialog": 0, "center_stage": 1, "top_hud": 2}
        parsed_blocks: list[tuple[int, str, str]] = []
        for blk in blocks:
            if isinstance(blk, dict):
                reg = str(blk.get("region") or "bottom_dialog").strip() or "bottom_dialog"
                txt = _norm_ws(str(blk.get("text") or ""))
            elif isinstance(blk, str):
                reg = "bottom_dialog"
                txt = _norm_ws(blk)
            else:
                continue
            if txt:
                parsed_blocks.append((region_priority.get(reg, 3), reg, txt))
        parsed_blocks.sort(key=lambda x: x[0])
        for _, reg, txt in parsed_blocks:
            ordered_blocks.append((reg, txt))

        # Combine multi-region evidence card descriptions on the same step when top_hud + center_stage split one sentence
        top_hud_txt = next((txt for reg, txt in ordered_blocks if reg == "top_hud" and len(txt) >= 14 and not _is_ui_chrome_noise(txt)), "")
        center_txt = next((txt for reg, txt in ordered_blocks if reg == "center_stage" and len(txt) >= 8 and not _is_ui_chrome_noise(txt)), "")
        if top_hud_txt and center_txt and len(top_hud_txt) >= 14:
            # Merge split OCR evidence descriptions (`top_hud` + `center_stage`) into one coherent entry
            merged_panel = _compact_cjk_spaces(f"{top_hud_txt} {center_txt}")
            ordered_blocks = [(reg, txt) for reg, txt in ordered_blocks if reg not in ("top_hud", "center_stage")]
            ordered_blocks.append(("evidence_panel", merged_panel))

        for reg, raw_txt in ordered_blocks:
            if reg == "bottom_dialog":
                cleaned = _strip_trailing_badges(raw_txt, trailing_badges)
            else:
                cleaned = _compact_cjk_spaces(_GENERIC_PANEL_CHROME_STRIP_RE.sub(" ", raw_txt))
            if _is_ui_chrome_noise(cleaned):
                continue
            speaker, body = _split_speaker_and_utterance(
                cleaned,
                region=reg,
                known_speaker_labels=known_speaker_labels,
                repeated_leading_tokens=repeated_leading_tokens,
            )
            if _is_ui_chrome_noise(body):
                continue
            dedup_key = _text_similarity_dedup_key(f"{speaker}:{body}")
            body_key = _text_similarity_dedup_key(body)
            if not body_key or body_key in global_seen_norms or dedup_key in global_seen_norms:
                continue
            if any(_is_near_duplicate(body_key, prev) for prev in recent_norms_by_region[reg][-24:]):
                continue
            global_seen_norms.add(dedup_key)
            global_seen_norms.add(body_key)
            recent_norms_by_region[reg].append(body_key)

            # Group consecutive narrative lines into coherent phase+region scenes for ±2 window continuity
            scene_bucket = "panel" if reg in ("evidence_panel", "top_hud", "center_stage") else "dialogue"
            scene_key = f"{fine_phase}:{scene_bucket}"
            entries.append(
                TimelineEntry(
                    index=len(entries),
                    step_index=step_idx,
                    run_id=run_id,
                    scenario_id=scenario_id,
                    scene_key=scene_key,
                    phase=macro_phase,
                    fine_phase=fine_phase,
                    region=reg,
                    speaker=speaker,
                    text=body,
                    raw_text=cleaned,
                )
            )

    # Enrich entity phrases dynamically from both `[Entities]` and discovered recurring speakers (`I2 = 0`)
    phrase_set: set[str] = set()
    for rec in entities_meta.values():
        lbl = str(rec.get("label") or "").strip().lower()
        if len(lbl) >= 2:
            phrase_set.add(lbl)
        ek_clean = re.sub(r"^(?:character|location|item|evidence|entity|place)_", "", str(rec.get("entity_key") or ""), flags=re.I).replace("_", " ").strip().lower()
        if len(ek_clean) >= 2 and not ek_clean.startswith("domscope"):
            phrase_set.add(ek_clean)
    for e in entries:
        if len(e.speaker) >= 2:
            phrase_set.add(e.speaker.lower())
        for m in _GENERIC_PLACE_SUFFIX_RE.findall(e.text):
            if len(m) >= 3 and not any(m.startswith(pref) for pref in _GENERIC_PLACE_MODIFIER_PREFIXES):
                phrase_set.add(m.lower())
        for m in _GENERIC_BRACKET_TERM_RE.findall(e.text):
            if 2 <= len(m) <= 10:
                phrase_set.add(m.lower())
    entity_phrases = sorted(phrase_set, key=lambda x: (-len(x), x))

    beats_with_scene: list[EpisodicBeatEntry] = []
    for b in raw_beats:
        _, b_fine = _assign_phases(b.step_index, total_steps)
        beats_with_scene.append(
            EpisodicBeatEntry(
                beat_id=b.beat_id,
                step_index=b.step_index,
                scene_key=f"{b_fine}:dialogue",
                summary=b.summary,
            )
        )

    phase_counts = dict(Counter(e.phase for e in entries))
    fine_phase_counts = dict(Counter(e.fine_phase for e in entries))
    return NarrativeTimeline(
        run_id=run_id,
        run_dir=run_dir,
        scenario_id=scenario_id,
        session_id=session_id,
        game_id=game_id,
        total_steps=total_steps,
        entries=entries,
        beats=beats_with_scene,
        entity_phrases=entity_phrases,
        entities_meta=entities_meta,
        tracked_facts=tracked_facts,
        phase_counts=phase_counts,
        fine_phase_counts=fine_phase_counts,
        raw_turns_snapshot=tuple(filtered_raw),
        restore_events_snapshot=filtered_restore_events,
        all_scenarios_snapshot=filtered_all_scenarios,
        scenario_explicit=bool(scenario_explicit),
    )


def extract_narrative_timeline(
    run_dir: Path | str,
    *,
    scenario_id: str | None = None,
    max_step: int | None = None,
) -> NarrativeTimeline:
    """Parse a clean, deduplicated, chronologically ordered active-worldline narrative timeline (strictly causal when `max_step` is set)."""
    root = Path(run_dir)
    raw_turns, raw_restore_events, _, sc_id, all_scenarios_snapshot = _load_raw_turns_and_restore_events(
        root,
        scenario_id=scenario_id,
        max_step=max_step,
    )
    return _build_narrative_timeline_from_raw_turns(
        raw_turns,
        run_id=root.name,
        run_dir=str(root),
        scenario_id=sc_id,
        restore_events=raw_restore_events,
        all_scenarios_snapshot=all_scenarios_snapshot,
        scenario_explicit=bool(scenario_id),
        max_step=max_step,
    )


# ---------------------------------------------------------------------------
# Component 2: M4-2 Aligned Hybrid CJK + Bigram BM25 Micro-Window Retriever
# ---------------------------------------------------------------------------


def tokenize_hybrid_narrative_text(
    raw_text: str,
    entity_phrases: Sequence[str] = (),
) -> dict[str, float]:
    """Python port of TS `M4-2` `tokenizeHybridNarrativeText` (`narrative-search.ts`).

    3-way hybrid weighting:
    1. Dynamic entity dictionary priority matching (`ent:<phrase>` @ 2.5x, `<phrase>` @ 1.5x);
    2. Exact numeric / clock / code preservation (`num:<tok>` @ 2.2x, `<tok>` @ 1.2x) + Latin/digit words (1.0x);
    3. CJK character Bigram sliding window (`bg:<c1c2>` @ 0.85x) for OOV proper nouns & OCR resilience.
    """
    weights: dict[str, float] = {}
    normalized = _norm_ws(raw_text).lower()
    if not normalized:
        return weights

    def _add(term: str, w: float) -> None:
        clean = term.strip()
        if clean:
            weights[clean] = weights.get(clean, 0.0) + w

    # Pass 1: Dynamic entity dictionary priority matching (2.5x boost)
    for raw_p in entity_phrases:
        phrase = raw_p.strip().lower()
        if len(phrase) < 2:
            continue
        pos = 0
        while pos < len(normalized):
            idx = normalized.find(phrase, pos)
            if idx < 0:
                break
            _add(f"ent:{phrase}", 2.5)
            _add(phrase, 1.5)
            pos = idx + len(phrase)

    # Pass 2a: Exact numeric / clock / code tokens
    for m in _NUMERIC_OR_TIME_RE.finditer(normalized):
        tok = m.group(0)
        _add(f"num:{tok}", 2.2)
        _add(tok, 1.2)

    # Pass 2b: Latin / alphanumeric words
    for m in _LATIN_OR_DIGIT_WORD_RE.finditer(normalized):
        w = m.group(0)
        if len(w) >= 2 or any(ch.isdigit() for ch in w):
            _add(w, 1.0)

    # Pass 3: CJK character Bigram sliding window (0.85x)
    collapsed_cjk = re.sub(r"([\u3400-\u9FFF])\s+(?=[\u3400-\u9FFF])", r"\1", normalized)
    for m in _HAN_RUN_RE.finditer(collapsed_cjk):
        run = m.group(0)
        for i in range(0, len(run) - 1):
            _add(f"bg:{run[i : i + 2]}", 0.85)

    return weights


def _compute_bm25_score(
    *,
    query_tokens: Sequence[tuple[str, float]],
    doc_tokens: dict[str, float],
    doc_len: float,
    avg_doc_len: float,
    doc_freq: dict[str, int],
    total_docs: int,
    k1: float = 1.5,
    b: float = 0.75,
) -> float:
    safe_avg = max(1.0, float(avg_doc_len))
    score = 0.0
    for term, q_weight in query_tokens:
        tf = doc_tokens.get(term, 0.0)
        if tf <= 0.0:
            continue
        df = doc_freq.get(term, 1)
        idf = math.log(1.0 + (total_docs - df + 0.5) / (df + 0.5))
        denom = tf + k1 * (1.0 - b + b * (doc_len / safe_avg))
        score += idf * ((tf * (k1 + 1.0)) / max(1e-6, denom)) * q_weight
    return score


class HybridNarrativeBM25Retriever:
    """Deterministic `M4-2`-aligned BM25 + CJK Bigram micro-context (`±2`) retriever."""

    def __init__(
        self,
        entries: Sequence[TimelineEntry],
        *,
        beats: Sequence[EpisodicBeatEntry] = (),
        entity_phrases: Sequence[str] = (),
        max_step: int | None = None,
    ) -> None:
        self.archive: list[TimelineEntry] = [
            e for e in entries if (max_step is None or e.step_index <= max_step)
        ]
        self.beats: list[EpisodicBeatEntry] = [
            b for b in beats if (max_step is None or b.step_index <= max_step)
        ]
        self.entity_phrases: list[str] = list(entity_phrases)
        self._index_to_pos: dict[int, int] = {e.index: pos for pos, e in enumerate(self.archive)}

        self._docs: list[dict[str, Any]] = []
        self._doc_freq: dict[str, int] = {}

        for line in self.archive:
            full_text = f"{line.speaker} {line.text}" if line.speaker else line.text
            tokens = tokenize_hybrid_narrative_text(full_text, self.entity_phrases)
            doc_len = sum(tokens.values())
            for term in tokens:
                self._doc_freq[term] = self._doc_freq.get(term, 0) + 1
            self._docs.append({"kind": "line", "line": line, "tokens": tokens, "doc_len": doc_len})

        for beat in self.beats:
            tokens = tokenize_hybrid_narrative_text(beat.summary, self.entity_phrases)
            doc_len = sum(tokens.values())
            for term in tokens:
                self._doc_freq[term] = self._doc_freq.get(term, 0) + 1
            self._docs.append({"kind": "beat", "beat": beat, "tokens": tokens, "doc_len": doc_len})

        self._total_docs = len(self._docs)
        self._avg_doc_len = (
            sum(d["doc_len"] for d in self._docs) / self._total_docs if self._total_docs > 0 else 1.0
        )

    def search(
        self,
        query: str,
        *,
        limit: int = 5,
        context_radius: int = 2,
        speaker: str | None = None,
        scene_key: str | None = None,
        include_beats: bool = True,
    ) -> dict[str, Any]:
        raw_q = _norm_ws(query)
        lim = min(8, max(1, int(limit)))
        rad = min(4, max(0, int(context_radius)))
        spk_f = str(speaker or "").strip().lower()
        scn_f = str(scene_key or "").strip().lower()

        if not raw_q or self._total_docs == 0:
            return {"query": raw_q, "total_archive_lines": len(self.archive), "hits": [], "formatted_summary": ""}

        q_map = tokenize_hybrid_narrative_text(raw_q, self.entity_phrases)
        q_tokens = list(q_map.items())
        if not q_tokens:
            return {"query": raw_q, "total_archive_lines": len(self.archive), "hits": [], "formatted_summary": ""}

        scored_lines: list[tuple[TimelineEntry, float]] = []
        scored_beats: list[tuple[EpisodicBeatEntry, float]] = []
        for doc in self._docs:
            if doc["kind"] == "line":
                ln: TimelineEntry = doc["line"]
                if spk_f and spk_f not in ln.speaker.lower():
                    continue
                if scn_f and scn_f not in ln.scene_key.lower():
                    continue
                sc = _compute_bm25_score(
                    query_tokens=q_tokens,
                    doc_tokens=doc["tokens"],
                    doc_len=doc["doc_len"],
                    avg_doc_len=self._avg_doc_len,
                    doc_freq=self._doc_freq,
                    total_docs=self._total_docs,
                )
                if sc > 0.0:
                    scored_lines.append((ln, sc))
            elif include_beats:
                bt: EpisodicBeatEntry = doc["beat"]
                if spk_f and spk_f not in bt.summary.lower():
                    continue
                if scn_f and scn_f not in bt.scene_key.lower():
                    continue
                sc = _compute_bm25_score(
                    query_tokens=q_tokens,
                    doc_tokens=doc["tokens"],
                    doc_len=doc["doc_len"],
                    avg_doc_len=self._avg_doc_len,
                    doc_freq=self._doc_freq,
                    total_docs=self._total_docs,
                )
                if sc > 0.0:
                    scored_beats.append((bt, sc * 1.05))

        scored_lines.sort(key=lambda x: (-x[1], -x[0].index))
        scored_beats.sort(key=lambda x: (-x[1], -x[0].step_index))

        raw_windows: list[dict[str, Any]] = []
        for line, sc in scored_lines[: lim * 2]:
            c_pos = self._index_to_pos.get(line.index)
            if c_pos is None:
                continue
            c_scene = line.scene_key
            start_pos = c_pos
            end_pos = c_pos
            for off in range(1, rad + 1):
                p = c_pos - off
                if p >= 0 and self.archive[p].scene_key == c_scene:
                    start_pos = p
                else:
                    break
            for off in range(1, rad + 1):
                n = c_pos + off
                if n < len(self.archive) and self.archive[n].scene_key == c_scene:
                    end_pos = n
                else:
                    break
            raw_windows.append(
                {
                    "start_pos": start_pos,
                    "end_pos": end_pos,
                    "scene_key": c_scene,
                    "max_score": sc,
                    "focal_indices": {line.index},
                }
            )

        merged: list[dict[str, Any]] = []
        for win in sorted(raw_windows, key=lambda w: w["start_pos"]):
            if merged and merged[-1]["scene_key"] == win["scene_key"] and win["start_pos"] <= merged[-1]["end_pos"] + 1:
                merged[-1]["end_pos"] = max(merged[-1]["end_pos"], win["end_pos"])
                merged[-1]["max_score"] = max(merged[-1]["max_score"], win["max_score"])
                merged[-1]["focal_indices"].update(win["focal_indices"])
            else:
                merged.append(win)

        candidate_hits: list[dict[str, Any]] = []
        for win in merged:
            win_lines = self.archive[win["start_pos"] : win["end_pos"] + 1]
            fmt_lines = []
            for l in win_lines:
                mk = "★" if l.index in win["focal_indices"] else " "
                body_str = f"{l.speaker}：{l.text}" if l.speaker else l.text
                fmt_lines.append(f"{mk} [#{l.index} | step {l.step_index} | {l.scene_key}] {body_str}")
            candidate_hits.append(
                {
                    "kind": "archive_window",
                    "score": round(float(win["max_score"]), 4),
                    "scene_key": win["scene_key"],
                    "matched_line_indices": sorted(win["focal_indices"]),
                    "step_range": [win_lines[0].step_index, win_lines[-1].step_index],
                    "lines": [
                        {
                            "index": l.index,
                            "step_index": l.step_index,
                            "speaker": l.speaker,
                            "text": l.text,
                            "is_focal_match": l.index in win["focal_indices"],
                        }
                        for l in win_lines
                    ],
                    "formatted_block": "\n".join(fmt_lines),
                }
            )

        if include_beats:
            for bt, sc in scored_beats[:2]:
                candidate_hits.append(
                    {
                        "kind": "episodic_beat",
                        "score": round(float(sc), 4),
                        "scene_key": bt.scene_key,
                        "beat_id": bt.beat_id,
                        "matched_line_indices": [],
                        "step_range": [bt.step_index, bt.step_index],
                        "lines": [
                            {
                                "index": -1,
                                "step_index": bt.step_index,
                                "speaker": "",
                                "text": bt.summary,
                                "is_focal_match": True,
                            }
                        ],
                        "formatted_block": f"★ [Beat {bt.beat_id} | step {bt.step_index} | {bt.scene_key}] {bt.summary}",
                    }
                )

        candidate_hits.sort(key=lambda h: -h["score"])
        final_hits = candidate_hits[:lim]
        formatted_summary = "\n".join(
            f"--- Hit {i + 1} (score={h['score']}) ---\n{h['formatted_block']}"
            for i, h in enumerate(final_hits)
        )
        return {
            "query": raw_q,
            "total_archive_lines": len(self.archive),
            "hits": final_hits,
            "formatted_summary": formatted_summary,
        }


# ---------------------------------------------------------------------------
# Component 3: Deterministic 60+ Cross-Horizon QA Generator (Zero Stem Leakage)
# ---------------------------------------------------------------------------


_CORE_ANSWER_PARTICLE_CHARS = frozenset("的是了在有和与把被对将从向于这那其我你他她它也都不就又还很太最更却但而因所若虽以之吧吗呢啊呀哦嗯嘛")
_CORE_ANSWER_STRICT_CLAUSE_SPLIT_RE = re.compile(
    r"[的是了在有被从于这那其我你他她它也都不就又还很太最更却但而因若虽以之吧吗呢啊呀哦嗯嘛，。！？、；：（）()【】《》「」“”\"'…·\-\s]+"
)
_CORE_ANSWER_FULL_PARTICLE_SPLIT_RE = re.compile(
    r"[的是了在有和与把被对将从向于这那其我你他她它也都不就又还很太最更却但而因所若虽以之吧吗呢啊呀哦嗯嘛，。！？、；：（）()【】《》「」“”\"'…·\-\s]+"
)


def _extract_core_answer_tokens(
    texts: Sequence[str],
    entity_phrases: Sequence[str] = (),
) -> set[str]:
    """Extract all substantive core answer tokens (full text, numbers/codes, entities, CJK segments, trigrams, and non-all-particle bigrams) (`P0-1`)."""
    tokens: set[str] = set()
    ent_lows = [str(p).strip().lower() for p in entity_phrases if len(str(p).strip()) >= 2]
    for raw in texts:
        clean = _compact_cjk_spaces(str(raw or ""))
        low = clean.lower()
        if len(low) >= 2:
            tokens.add(low)
        # 1) All numeric / clock / code / alphanumeric tokens (e.g. `776655`, `14:30`, `A90421877`)
        for m in _NUMERIC_OR_TIME_RE.finditer(low):
            tokens.add(m.group(0))
        for m in re.finditer(r"[a-z0-9_]{2,}", low):
            tok = m.group(0)
            if any(ch.isdigit() for ch in tok) or len(tok) >= 3:
                tokens.add(tok)
        # 2) Any known dynamic entity phrase occurring inside the answer
        for ep in ent_lows:
            if ep in low:
                tokens.add(ep)
        # 3) Content-word segments split by punctuation & particles (NO `_GENERIC_CJK_STOPWORDS` exemption for answer tokens, `P0-1`!)
        for split_re in (_CORE_ANSWER_STRICT_CLAUSE_SPLIT_RE, _CORE_ANSWER_FULL_PARTICLE_SPLIT_RE):
            for seg in split_re.split(low):
                seg_s = seg.strip()
                if len(seg_s) >= 2 and not all(ch in _CORE_ANSWER_PARTICLE_CHARS for ch in seg_s):
                    tokens.add(seg_s)
        # 4) Substantive CJK lexical runs (>=2 chars), trigrams (>=3 chars), and bigrams (skip ONLY pure all-particle combos!)
        for m in _HAN_RUN_RE.finditer(low):
            run = m.group(0)
            if len(run) >= 2 and not all(ch in _CORE_ANSWER_PARTICLE_CHARS for ch in run):
                tokens.add(run)
            for i in range(0, len(run) - 1):
                bg = run[i : i + 2]
                # P0-1: Zero stopword exemption — e.g. `对话` / `门把` / `把手` inside an answer are NEVER skipped!
                if all(ch in _CORE_ANSWER_PARTICLE_CHARS for ch in bg):
                    continue
                tokens.add(bg)
            for i in range(0, len(run) - 2):
                tg = run[i : i + 3]
                if all(ch in _CORE_ANSWER_PARTICLE_CHARS for ch in tg):
                    continue
                tokens.add(tg)
    return tokens


def _extract_non_leaking_cue_terms(
    text: str,
    *,
    forbidden_substrings: Sequence[str],
    neighbor_text: str = "",
    entity_phrases: Sequence[str] = (),
    max_terms: int = 3,
) -> list[str]:
    """Build concise, realistic contextual search cues strictly excluding every core answer token (`P0-1`)."""
    core_forb = _extract_core_answer_tokens(forbidden_substrings, entity_phrases=entity_phrases)
    forb_sorted = sorted(core_forb, key=len, reverse=True)

    cleaned = _compact_cjk_spaces(_GENERIC_PANEL_CHROME_STRIP_RE.sub(" ", text))
    for f in forb_sorted:
        if len(f) >= 2:
            cleaned = re.sub(re.escape(f), " ", cleaned, flags=re.I)

    combined = cleaned
    if neighbor_text:
        nb_clean = _compact_cjk_spaces(_GENERIC_PANEL_CHROME_STRIP_RE.sub(" ", neighbor_text))
        for f in forb_sorted:
            if len(f) >= 2:
                nb_clean = re.sub(re.escape(f), " ", nb_clean, flags=re.I)
        combined = f"{cleaned} {nb_clean}"

    chunks: list[str] = []
    seen: set[str] = set()
    for part in re.split(r"[，。！？、；：（）()【】《》「」“”\"'…·\-\s]+", combined):
        p = part.strip()
        if len(p) < 2:
            continue
        if p in _GENERIC_CJK_STOPWORDS:
            continue
        if len(p) > 8:
            p = p[:8]
        p_low = p.lower()
        if any(ft in p_low for ft in core_forb if len(ft) >= 2):
            continue
        if p_low not in seen:
            seen.add(p_low)
            chunks.append(p)
        if len(chunks) >= max_terms:
            break
    return chunks


def _split_clauses(text: str) -> list[str]:
    raw_parts = re.split(r"[，。！？；…]+", _compact_cjk_spaces(text))
    return [p.strip(" （）()【】“”\"'·-—") for p in raw_parts if len(p.strip(" （）()【】“”\"'·-—")) >= 4]


def _qa_passes_zero_leakage(
    *,
    question: str,
    retrieval_query: str,
    evidence_substring: str,
    expected_answers: Sequence[str],
    archive: Sequence[TimelineEntry],
    gt_line_indices: Sequence[int],
    entity_phrases: Sequence[str] = (),
) -> bool:
    """Hard gate: zero full-answer OR core-answer-token leakage in `question` or `retrieval_query` (`P0-1`)."""
    ev = _compact_cjk_spaces(evidence_substring)
    if len(ev) < 2:
        return False
    q_low = _compact_cjk_spaces(question).lower()
    rq_low = _compact_cjk_spaces(retrieval_query).lower()
    core_tokens = _extract_core_answer_tokens([ev, *expected_answers], entity_phrases=entity_phrases)
    for tok in core_tokens:
        if len(tok) >= 2 and (tok in q_low or tok in rq_low):
            return False
    if len(tokenize_hybrid_narrative_text(retrieval_query, entity_phrases)) < 2:
        return False
    # Verify exact substring appears in at least one ground-truth archive line
    by_idx = {e.index: e for e in archive}
    matched_any = False
    for idx in gt_line_indices:
        ent = by_idx.get(idx)
        if ent is None:
            continue
        full = _compact_cjk_spaces(f"{ent.speaker}：{ent.text}" if ent.speaker else ent.text)
        if ev in full:
            matched_any = True
            break
    return matched_any


def _resolve_causal_prefix_timeline(
    timeline: NarrativeTimeline,
    eval_step: int,
) -> NarrativeTimeline:
    """Re-extract strict causal prefix `<= eval_step` (re-ranking multi-scenario snapshots when auto-selected), failing closed if no raw source exists (`P1-3`)."""
    if eval_step < 0:
        raise ValueError(f"eval_at_step must be >= 0, got {eval_step}")
    has_multi_auto = (len(timeline.all_scenarios_snapshot) > 1) and (not timeline.scenario_explicit)
    # P1-3b: Require `eval_step > 0` for early return so explicit `eval_at_step=0` on a sourceless `total_steps=0` shell ALWAYS fails closed!
    if eval_step > 0 and eval_step >= int(timeline.total_steps) and not has_multi_auto:
        return timeline

    # Priority 1: In-memory all-scenario snapshot (re-ranks auto-selected scenarios causally, or slices matching explicit scenario)
    if timeline.all_scenarios_snapshot:
        if timeline.scenario_explicit:
            matched_sc = next(
                (item for item in timeline.all_scenarios_snapshot if item[0] == timeline.scenario_id),
                None,
            )
            if matched_sc is not None:
                chosen_sc, _, sc_turns, chosen_restores = matched_sc
                chosen_turns = [
                    t
                    for t in sc_turns
                    if isinstance(t, dict) and int(t.get("stepIndex") or 0) <= eval_step
                ]
                return _build_narrative_timeline_from_raw_turns(
                    chosen_turns,
                    run_id=timeline.run_id,
                    run_dir=timeline.run_dir,
                    scenario_id=chosen_sc,
                    restore_events=chosen_restores,
                    all_scenarios_snapshot=timeline.all_scenarios_snapshot,
                    scenario_explicit=True,
                    max_step=eval_step,
                )
        else:
            scored = [
                (
                    sc_name,
                    sort_key,
                    [
                        t
                        for t in sc_turns
                        if isinstance(t, dict) and int(t.get("stepIndex") or 0) <= eval_step
                    ],
                    sc_restores,
                )
                for sc_name, sort_key, sc_turns, sc_restores in timeline.all_scenarios_snapshot
            ]
            chosen_sc, _, chosen_turns, chosen_restores = max(
                scored,
                key=lambda item: (len(item[2]), item[1]),
            )
            return _build_narrative_timeline_from_raw_turns(
                chosen_turns,
                run_id=timeline.run_id,
                run_dir=timeline.run_dir,
                scenario_id=chosen_sc,
                restore_events=chosen_restores,
                all_scenarios_snapshot=timeline.all_scenarios_snapshot,
                scenario_explicit=False,
                max_step=eval_step,
            )

    # Priority 2: Single-scenario in-memory raw snapshot
    if timeline.raw_turns_snapshot:
        return _build_narrative_timeline_from_raw_turns(
            timeline.raw_turns_snapshot,
            run_id=timeline.run_id,
            run_dir=timeline.run_dir,
            scenario_id=timeline.scenario_id,
            restore_events=timeline.restore_events_snapshot,
            all_scenarios_snapshot=timeline.all_scenarios_snapshot,
            scenario_explicit=timeline.scenario_explicit,
            max_step=eval_step,
        )

    # Priority 3: Backing disk `run_dir` (re-ranks scenarios causally unless `scenario_explicit=True`)
    run_path = Path(timeline.run_dir) if str(timeline.run_dir or "").strip() else None
    if run_path is not None and run_path.is_dir():
        return extract_narrative_timeline(
            run_path,
            scenario_id=timeline.scenario_id if timeline.scenario_explicit else None,
            max_step=eval_step,
        )

    raise ValueError(
        f"Cannot construct strict causal prefix at eval_at_step={eval_step} (total_steps={timeline.total_steps}) "
        "without raw_turns_snapshot/all_scenarios_snapshot or an accessible run_dir (fail-closed)."
    )


def generate_courtroom_qa_suite(
    timeline: NarrativeTimeline,
    *,
    min_questions: int = 60,
    max_questions: int = 96,
    eval_at_step: int | None = None,
) -> dict[str, Any]:
    """Deterministically generate >= 60 zero-stem-leakage cross-horizon QA items with strict causal prefix invariance (`P0-1`, `P1-3`)."""
    eval_step = int(timeline.total_steps) if eval_at_step is None else int(eval_at_step)
    if eval_step < 0:
        raise ValueError(f"eval_at_step must be >= 0, got {eval_step}")
    # P1-3: Strictly rebuild timeline from raw turns `<= eval_step` (in-memory all-scenario/raw snapshot OR disk `run_dir`, fail-closed otherwise)!
    if eval_at_step is not None:
        timeline = _resolve_causal_prefix_timeline(timeline, eval_step)
    scoped_entity_phrases = list(timeline.entity_phrases)

    entries = [e for e in timeline.entries if e.step_index <= eval_step]
    scoped_beats = [b for b in timeline.beats if b.step_index <= eval_step]
    candidates: list[dict[str, Any]] = []
    seen_ev_keys: set[tuple[str, int]] = set()
    used_entry_for_cat: set[tuple[int, str]] = set()

    def _neighbor_text(pos: int) -> str:
        parts: list[str] = []
        cur_scene = entries[pos].scene_key
        if pos - 1 >= 0 and entries[pos - 1].scene_key == cur_scene:
            parts.append(entries[pos - 1].text)
        if pos + 1 < len(entries) and entries[pos + 1].scene_key == cur_scene:
            parts.append(entries[pos + 1].text)
        return " ".join(parts)

    def _matching_indices_for_evidence(ev: str, center_pos: int, query_cues: Sequence[str], window_steps: int = 10) -> tuple[list[int], list[int]]:
        c_ent = entries[center_pos]
        c_step = c_ent.step_index
        idxs: list[int] = [c_ent.index]
        steps: list[int] = [c_step]
        norm_cues = [c.lower() for c in query_cues if len(c) >= 2]
        for e in entries:
            if e.index == c_ent.index or abs(e.step_index - c_step) > window_steps:
                continue
            full = _compact_cjk_spaces(f"{e.speaker}：{e.text}" if e.speaker else e.text)
            if ev in full and (not norm_cues or any(ck in full.lower() for ck in norm_cues)):
                idxs.append(e.index)
                steps.append(e.step_index)
        return sorted(set(idxs)), [min(steps), max(steps)]

    def _try_add(
        *,
        pos: int,
        category: str,
        question: str,
        retrieval_query: str,
        expected_answers: list[str],
        evidence_substring: str,
        priority: int,
    ) -> bool:
        ent = entries[pos]
        if (ent.index, category) in used_entry_for_cat:
            return False
        ev_clean = _compact_cjk_spaces(evidence_substring)
        dedup_k = (ev_clean.lower(), ent.step_index // 5)
        if dedup_k in seen_ev_keys:
            return False
        gt_idxs, gt_step_range = _matching_indices_for_evidence(ev_clean, pos, retrieval_query.split())
        if not _qa_passes_zero_leakage(
            question=question,
            retrieval_query=retrieval_query,
            evidence_substring=ev_clean,
            expected_answers=expected_answers,
            archive=entries,
            gt_line_indices=gt_idxs,
            entity_phrases=scoped_entity_phrases,
        ):
            return False
        seen_ev_keys.add(dedup_k)
        used_entry_for_cat.add((ent.index, category))
        candidates.append(
            {
                "priority": priority,
                "pos": pos,
                "category": category,
                "phase": ent.phase,
                "fine_phase": ent.fine_phase,
                "question": _norm_ws(question),
                "retrieval_query": _norm_ws(retrieval_query),
                "expected_answers": expected_answers,
                "evidence_substring": ev_clean,
                "ground_truth_step_range": gt_step_range,
                "ground_truth_line_indices": gt_idxs,
                "eval_at_step": eval_step,
                "source_speaker": ent.speaker,
                "source_region": ent.region,
            }
        )
        return True

    # Pass A: Temporal / Numeric / Code / Location clues (highest objective precision)
    for pos, ent in enumerate(entries):
        nb = _neighbor_text(pos)
        for rx, cue_label in (
            (_GENERIC_TIME_OR_DATE_RE, "时间或年龄信息"),
            (_GENERIC_CODE_ID_RE, "编号或证件号"),
            (_GENERIC_PLACE_SUFFIX_RE, "地点或机构名称"),
        ):
            for m in rx.finditer(ent.text):
                tok = m.group(0).strip()
                if len(tok) < 2:
                    continue
                if rx is _GENERIC_PLACE_SUFFIX_RE and any(tok.startswith(pref) for pref in _GENERIC_PLACE_MODIFIER_PREFIXES):
                    continue
                cues = _extract_non_leaking_cue_terms(
                    f"{ent.speaker} {ent.text}",
                    forbidden_substrings=[tok],
                    neighbor_text=nb,
                    entity_phrases=scoped_entity_phrases,
                    max_terms=3,
                )
                if len(cues) < 2:
                    continue
                cue_desc = "、".join(cues[:3])
                rq = " ".join(cues[:3])
                q = f"在提及“{cue_desc}”的相关剧情或档案记录中，具体记载的{cue_label}是什么？"
                _try_add(
                    pos=pos,
                    category="temporal_numeric_location_clue",
                    question=q,
                    retrieval_query=rq,
                    expected_answers=[tok],
                    evidence_substring=tok,
                    priority=1,
                )

    # Pass B: Item / Evidence / Bracketed record properties
    for pos, ent in enumerate(entries):
        nb = _neighbor_text(pos)
        if ent.region in ("evidence_panel", "center_stage", "top_hud") and len(ent.text) >= 14:
            clauses = _split_clauses(ent.text)
            if len(clauses) >= 2:
                # Use leading clause(s) as cue and the substantive detail clause as target evidence
                cue_part = clauses[0]
                ans_part = max(clauses[1:], key=len)
                if len(ans_part) > 22:
                    ans_part = ans_part[:22]
                cues = _extract_non_leaking_cue_terms(
                    cue_part,
                    forbidden_substrings=[ans_part],
                    neighbor_text=nb,
                    entity_phrases=scoped_entity_phrases,
                    max_terms=3,
                )
                if len(cues) >= 2 and len(ans_part) >= 5:
                    q = f"关于档案/证物面板中与“{'、'.join(cues[:3])}”相关的条目，其详细描述中记录了什么关键信息？"
                    _try_add(
                        pos=pos,
                        category="item_evidence_property",
                        question=q,
                        retrieval_query=" ".join(cues[:3]),
                        expected_answers=[ans_part],
                        evidence_substring=ans_part,
                        priority=1,
                    )
        for bm in _GENERIC_BRACKET_TERM_RE.finditer(ent.text):
            term = bm.group(1).strip()
            if not (2 <= len(term) <= 14):
                continue
            cues = _extract_non_leaking_cue_terms(
                f"{ent.speaker} {ent.text}",
                forbidden_substrings=[term],
                neighbor_text=nb,
                entity_phrases=scoped_entity_phrases,
                max_terms=3,
            )
            if len(cues) >= 2:
                q = f"在涉及“{'、'.join(cues[:3])}”的剧情记录中，被特别提及的具体名称或引述内容是什么？"
                _try_add(
                    pos=pos,
                    category="item_evidence_property",
                    question=q,
                    retrieval_query=" ".join(cues[:3]),
                    expected_answers=[term],
                    evidence_substring=term,
                    priority=2,
                )

    # Pass C: Contradiction, refutation & deduction turns (generic discourse markers)
    for pos, ent in enumerate(entries):
        if not any(mk in ent.text for mk in _GENERIC_CONTRAST_OR_DEDUCTION_MARKERS):
            continue
        clauses = _split_clauses(ent.text)
        nb = _neighbor_text(pos)
        if len(clauses) >= 2:
            # Pair premise clause + neighbor context -> ask for the concluding/rebuttal clause
            cue_src = f"{ent.speaker} {clauses[0]}"
            ans_clause = clauses[-1] if len(clauses[-1]) >= 6 else max(clauses[1:], key=len)
            if len(ans_clause) > 22:
                ans_clause = ans_clause[:22]
            cues = _extract_non_leaking_cue_terms(
                cue_src,
                forbidden_substrings=[ans_clause],
                neighbor_text=nb,
                entity_phrases=scoped_entity_phrases,
                max_terms=3,
            )
            if len(cues) >= 2 and len(ans_clause) >= 6:
                spk_hint = f"角色“{ent.speaker}”" if ent.speaker else "对话中"
                q = f"当剧情讨论到“{'、'.join(cues[:3])}”时，{spk_hint}作出的具体反驳、判断或补充结论是什么？"
                _try_add(
                    pos=pos,
                    category="contradiction_and_deduction",
                    question=q,
                    retrieval_query=" ".join(cues[:3]),
                    expected_answers=[ans_clause],
                    evidence_substring=ans_clause,
                    priority=2,
                )
        elif len(ent.text) >= 10 and pos > 0 and entries[pos - 1].scene_key == ent.scene_key:
            prev_ent = entries[pos - 1]
            ans_clause = ent.text[:22]
            cues = _extract_non_leaking_cue_terms(
                f"{prev_ent.speaker} {prev_ent.text}",
                forbidden_substrings=[ans_clause],
                entity_phrases=scoped_entity_phrases,
                max_terms=3,
            )
            if len(cues) >= 2:
                q = f"在紧接“{'、'.join(cues[:3])}”之后，针对该说法提出的回应或推理结论是什么？"
                _try_add(
                    pos=pos,
                    category="contradiction_and_deduction",
                    question=q,
                    retrieval_query=" ".join(cues[:3]),
                    expected_answers=[ans_clause],
                    evidence_substring=ans_clause,
                    priority=3,
                )

    # Pass D: Speaker attribution & substantive dialogue recall across ALL phases
    for pos, ent in enumerate(entries):
        if not ent.speaker or len(ent.text) < 10:
            continue
        nb = _neighbor_text(pos)
        clauses = _split_clauses(ent.text)
        # D1: Who said `tail_quote`? Use verbatim `speaker：head_snip` as unique non-leaking evidence_substring
        # so naive recency matching cannot cheat on a recurring speaker name 150 steps later!
        if len(clauses) >= 2:
            tail_quote = clauses[-1][:20].rstrip("，。！？ ")
            head_snip = ent.text[:8]
            ev_who = f"{ent.speaker}：{head_snip}"
            cues_who = _extract_non_leaking_cue_terms(
                tail_quote,
                forbidden_substrings=[ent.speaker, head_snip, ev_who],
                entity_phrases=scoped_entity_phrases,
                max_terms=3,
            )
            if len(cues_who) >= 1 and len(tail_quote) >= 6 and ent.speaker not in tail_quote and head_snip not in tail_quote:
                q_who = f"在剧情对话中，是谁说出了与“{tail_quote}”相关的话？"
                _try_add(
                    pos=pos,
                    category="speaker_utterance_attribution",
                    question=q_who,
                    retrieval_query=" ".join(cues_who[:3]),
                    expected_answers=[ent.speaker],
                    evidence_substring=ev_who,
                    priority=3,
                )

        # D2: Given speaker + first clause / preceding turn, recall second clause detail
        if len(clauses) >= 2:
            ans_detail = clauses[-1] if len(clauses[-1]) >= 6 else max(clauses[1:], key=len)
            if len(ans_detail) > 22:
                ans_detail = ans_detail[:22]
            cues_what = _extract_non_leaking_cue_terms(
                f"{ent.speaker} {clauses[0]}",
                forbidden_substrings=[ans_detail],
                neighbor_text=nb,
                entity_phrases=scoped_entity_phrases,
                max_terms=3,
            )
            if len(cues_what) >= 2 and len(ans_detail) >= 6:
                q_what = f"角色“{ent.speaker}”在谈及“{'、'.join(cues_what[:3])}”时，进一步说明了什么具体细节？"
                _try_add(
                    pos=pos,
                    category="speaker_utterance_attribution",
                    question=q_what,
                    retrieval_query=" ".join(cues_what[:3]),
                    expected_answers=[ans_detail],
                    evidence_substring=ans_detail,
                    priority=4,
                )

    # Deterministic phase-balanced selection up to `max_questions` (preserving full phase coverage!)
    # Sort deterministically by `(priority, pos, category)`
    candidates.sort(key=lambda c: (int(c["priority"]), int(c["pos"]), str(c["category"])))
    by_fine_phase: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in candidates:
        by_fine_phase[c["fine_phase"]].append(c)

    selected: list[dict[str, Any]] = []
    selected_ids: set[int] = set()
    fine_phase_order = [
        "early_investigation",
        "pre_trial",
        "courtroom_reasoning",
        "courtroom_evidence_presentation",
    ]
    # Round-robin across all 4 fine phases first to guarantee balanced multi-act coverage
    pointers = {fp: 0 for fp in fine_phase_order}
    progressed = True
    while len(selected) < max_questions and progressed:
        progressed = False
        for fp in fine_phase_order:
            pool = by_fine_phase.get(fp) or []
            while pointers[fp] < len(pool):
                cand = pool[pointers[fp]]
                pointers[fp] += 1
                cid = id(cand)
                if cid not in selected_ids:
                    selected_ids.add(cid)
                    selected.append(cand)
                    progressed = True
                    break
            if len(selected) >= max_questions:
                break

    # Final chronological sort so question IDs are stable & readable
    selected.sort(key=lambda c: (c["ground_truth_step_range"][0], c["category"], c["evidence_substring"]))
    qa_items: list[LongHorizonQAItem] = []
    for idx, c in enumerate(selected, start=1):
        qa_items.append(
            LongHorizonQAItem(
                question_id=f"lhqa_{idx:03d}",
                category=c["category"],
                phase=c["phase"],
                fine_phase=c["fine_phase"],
                question=c["question"],
                retrieval_query=c["retrieval_query"],
                expected_answers=c["expected_answers"],
                evidence_substring=c["evidence_substring"],
                ground_truth_step_range=c["ground_truth_step_range"],
                ground_truth_line_indices=c["ground_truth_line_indices"],
                eval_at_step=c["eval_at_step"],
                source_speaker=c["source_speaker"],
                source_region=c["source_region"],
            )
        )

    # Independent post-generation verification over EVERY emitted QA item (`P0-1`, never hardcode True!)
    zero_leakage_violations = sum(
        1
        for q in qa_items
        if not _qa_passes_zero_leakage(
            question=q.question,
            retrieval_query=q.retrieval_query,
            evidence_substring=q.evidence_substring,
            expected_answers=q.expected_answers,
            archive=entries,
            gt_line_indices=q.ground_truth_line_indices,
            entity_phrases=scoped_entity_phrases,
        )
    )
    future_step_violations = sum(
        1 for q in qa_items if max(q.ground_truth_step_range) > eval_step
    )
    qa_zero_leakage_verified = (
        len(qa_items) > 0 and zero_leakage_violations == 0 and future_step_violations == 0
    )

    return {
        "schemaVersion": "v4_7_long_horizon_qa_suite.v1",
        "run_id": timeline.run_id,
        "run_dir": timeline.run_dir,
        "scenario_id": timeline.scenario_id,
        "session_id": timeline.session_id,
        "game_id": timeline.game_id,
        "total_steps": timeline.total_steps,
        "eval_at_step": eval_step,
        "timeline_entry_count": len(entries),
        "episodic_beat_count": len(scoped_beats),
        "entity_phrase_count": len(scoped_entity_phrases),
        "question_count": len(qa_items),
        "min_questions_target": int(min_questions),
        "target_met": len(qa_items) >= int(min_questions),
        "counts_by_phase": dict(Counter(q.phase for q in qa_items)),
        "counts_by_fine_phase": dict(Counter(q.fine_phase for q in qa_items)),
        "counts_by_category": dict(Counter(q.category for q in qa_items)),
        "zero_stem_leakage_violations": zero_leakage_violations,
        "future_step_violations": future_step_violations,
        "zero_stem_leakage_verified": qa_zero_leakage_verified,
        "qa_zero_leakage_verified": qa_zero_leakage_verified,
        "timeline": [e.to_dict() for e in entries],
        "questions": [q.to_dict() for q in qa_items],
    }


# ---------------------------------------------------------------------------
# Component 4: Arm A (BM25+Bigram ±2 Top-5) vs Arm B (Recent 15 Steps) A/B Eval
# ---------------------------------------------------------------------------


def _format_eval_line_text(line: dict[str, Any]) -> str:
    spk = str(line.get("speaker") or "").strip()
    txt = str(line.get("text") or "").strip()
    return _compact_cjk_spaces(f"{spk}：{txt}" if spk else txt)


def _evaluate_window_hit(lines: Sequence[dict[str, Any]], item: dict[str, Any]) -> dict[str, bool]:
    """Strictly symmetric hit judge shared verbatim by BOTH Arm A and Arm B (`P1-2`).

    Computes two identical-criterion metrics for any retrieved/recency window `lines`:
    - `single_line_exact_hit`: a SINGLE line `l` inside `lines` simultaneously satisfies
      `gt_lo <= l['step_index'] <= gt_hi` AND `evidence_substring in formatted_line(l)`.
    - `window_combined_hit`: `evidence_substring` appears in the concatenated window lines AND
      at least one line in `lines` lies inside `[gt_lo, gt_hi]`.
    - `evidence_substring_hit`: `evidence_substring` appears anywhere in the concatenated window lines.
    """
    ev = _compact_cjk_spaces(str(item.get("evidence_substring") or ""))
    gt_lo, gt_hi = [int(x) for x in (item.get("ground_truth_step_range") or [0, 0])]
    if not ev or not lines:
        return {
            "evidence_substring_hit": False,
            "single_line_exact_hit": False,
            "window_combined_hit": False,
        }
    formatted_lines: list[tuple[int, str]] = [
        (int(l.get("step_index") or 0), _format_eval_line_text(l))
        for l in lines
    ]
    combined = "\n".join(txt for _, txt in formatted_lines)
    ev_hit = ev in combined
    any_step_in_range = any(gt_lo <= st <= gt_hi for st, _ in formatted_lines)
    single_line_hit = any((gt_lo <= st <= gt_hi) and (ev in txt) for st, txt in formatted_lines)
    return {
        "evidence_substring_hit": ev_hit,
        "single_line_exact_hit": single_line_hit,
        "window_combined_hit": bool(ev_hit and any_step_in_range),
    }


def run_retrieval_ab_benchmark(
    timeline: NarrativeTimeline,
    qa_suite: dict[str, Any],
    *,
    arm_a_top_k: int = 5,
    arm_a_context_radius: int = 2,
    arm_b_recent_steps: int = 15,
    supplementary_timelines: Sequence[NarrativeTimeline] = (),
) -> dict[str, Any]:
    """Compare Arm A (Full-Timeline BM25 + Bigram ±2 Top-5) vs Arm B (Naive Recent-15-Step Window) using identical criteria (`P1-2`, `P1-3`)."""
    questions = list(qa_suite.get("questions") or [])
    raw_eval_step = qa_suite.get("eval_at_step")
    eval_step = int(timeline.total_steps) if raw_eval_step is None else int(raw_eval_step)
    if eval_step < 0:
        raise ValueError(f"eval_at_step must be >= 0, got {eval_step}")
    if raw_eval_step is not None or eval_step < int(timeline.total_steps):
        timeline = _resolve_causal_prefix_timeline(timeline, eval_step)
    scoped_phrases = list(timeline.entity_phrases)

    retriever = HybridNarrativeBM25Retriever(
        timeline.entries,
        beats=timeline.beats,
        entity_phrases=scoped_phrases,
        max_step=eval_step,
    )

    recency_lo = 0 if eval_step == 0 else max(1, eval_step - max(1, int(arm_b_recent_steps)) + 1)
    recency_entries = (
        []
        if eval_step == 0
        else [e for e in timeline.entries if recency_lo <= e.step_index <= eval_step]
    )
    recency_lines: list[dict[str, Any]] = [
        {
            "index": e.index,
            "step_index": e.step_index,
            "speaker": e.speaker,
            "text": e.text,
        }
        for e in recency_entries
    ]
    recency_block = "\n".join(_format_eval_line_text(l) for l in recency_lines)

    per_q_results: list[dict[str, Any]] = []
    buckets_phase: dict[str, list[dict[str, Any]]] = defaultdict(list)
    buckets_fine: dict[str, list[dict[str, Any]]] = defaultdict(list)
    buckets_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for q in questions:
        res_a = retriever.search(
            str(q["retrieval_query"]),
            limit=arm_a_top_k,
            context_radius=arm_a_context_radius,
            include_beats=True,
        )
        hits_a = res_a["hits"]
        first_ev_rank: int | None = None
        first_single_rank: int | None = None
        first_combined_rank: int | None = None
        for r_idx, h in enumerate(hits_a, start=1):
            ev_res = _evaluate_window_hit(h.get("lines") or (), q)
            if ev_res["evidence_substring_hit"] and first_ev_rank is None:
                first_ev_rank = r_idx
            if ev_res["single_line_exact_hit"] and first_single_rank is None:
                first_single_rank = r_idx
            if ev_res["window_combined_hit"] and first_combined_rank is None:
                first_combined_rank = r_idx

        arm_a_ev_hit = first_ev_rank is not None
        arm_a_single_hit = first_single_rank is not None
        arm_a_combined_hit = first_combined_rank is not None
        arm_a_rr = (1.0 / first_single_rank) if first_single_rank is not None else 0.0
        arm_a_chars = len(res_a["formatted_summary"])

        # Arm B evaluated with the EXACT SAME `_evaluate_window_hit` function (`P1-2`)!
        b_res = _evaluate_window_hit(recency_lines, q)
        arm_b_ev_hit = b_res["evidence_substring_hit"]
        arm_b_single_hit = b_res["single_line_exact_hit"]
        arm_b_combined_hit = b_res["window_combined_hit"]

        ev = _compact_cjk_spaces(str(q.get("evidence_substring") or ""))
        row = {
            "question_id": q["question_id"],
            "category": q["category"],
            "phase": q["phase"],
            "fine_phase": q["fine_phase"],
            "ground_truth_step_range": q["ground_truth_step_range"],
            "evidence_substring": ev,
            "retrieval_query": q["retrieval_query"],
            "arm_a_evidence_hit": arm_a_ev_hit,
            "arm_a_single_line_exact_hit": arm_a_single_hit,
            "arm_a_window_combined_hit": arm_a_combined_hit,
            "arm_a_strict_grounded_hit": arm_a_single_hit,
            "arm_a_first_rank": first_single_rank,
            "arm_a_reciprocal_rank": round(arm_a_rr, 4),
            "arm_a_returned_hits": len(hits_a),
            "arm_a_returned_chars": arm_a_chars,
            "arm_b_evidence_hit": arm_b_ev_hit,
            "arm_b_single_line_exact_hit": arm_b_single_hit,
            "arm_b_window_combined_hit": arm_b_combined_hit,
            "arm_b_strict_grounded_hit": arm_b_single_hit,
            "arm_b_window_step_range": [recency_lo, eval_step],
        }
        per_q_results.append(row)
        buckets_phase[q["phase"]].append(row)
        buckets_fine[q["fine_phase"]].append(row)
        buckets_cat[q["category"]].append(row)

    def _agg(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
        n = len(rows)
        if n == 0:
            return {
                "count": 0,
                "arm_a_evidence_hit_rate": 0.0,
                "arm_a_single_line_exact_hit_rate": 0.0,
                "arm_a_window_combined_hit_rate": 0.0,
                "arm_a_strict_grounded_hit_rate": 0.0,
                "arm_a_recall_at_1": 0.0,
                "arm_a_recall_at_3": 0.0,
                "arm_a_recall_at_5": 0.0,
                "arm_a_mrr": 0.0,
                "arm_b_evidence_hit_rate": 0.0,
                "arm_b_single_line_exact_hit_rate": 0.0,
                "arm_b_window_combined_hit_rate": 0.0,
                "arm_b_strict_grounded_hit_rate": 0.0,
                "evidence_hit_gain": 0.0,
                "single_line_exact_gain": 0.0,
                "window_combined_gain": 0.0,
                "strict_grounded_gain": 0.0,
                "arm_a_avg_chars": 0.0,
            }
        a_ev = sum(1 for r in rows if r["arm_a_evidence_hit"]) / n
        a_sl = sum(1 for r in rows if r["arm_a_single_line_exact_hit"]) / n
        a_wc = sum(1 for r in rows if r["arm_a_window_combined_hit"]) / n
        r1 = sum(1 for r in rows if r["arm_a_first_rank"] is not None and r["arm_a_first_rank"] <= 1) / n
        r3 = sum(1 for r in rows if r["arm_a_first_rank"] is not None and r["arm_a_first_rank"] <= 3) / n
        r5 = sum(1 for r in rows if r["arm_a_first_rank"] is not None and r["arm_a_first_rank"] <= 5) / n
        mrr = sum(float(r["arm_a_reciprocal_rank"]) for r in rows) / n
        b_ev = sum(1 for r in rows if r["arm_b_evidence_hit"]) / n
        b_sl = sum(1 for r in rows if r["arm_b_single_line_exact_hit"]) / n
        b_wc = sum(1 for r in rows if r["arm_b_window_combined_hit"]) / n
        avg_c = sum(int(r["arm_a_returned_chars"]) for r in rows) / n
        return {
            "count": n,
            "arm_a_evidence_hit_rate": round(a_ev, 4),
            "arm_a_single_line_exact_hit_rate": round(a_sl, 4),
            "arm_a_window_combined_hit_rate": round(a_wc, 4),
            "arm_a_strict_grounded_hit_rate": round(a_sl, 4),
            "arm_a_recall_at_1": round(r1, 4),
            "arm_a_recall_at_3": round(r3, 4),
            "arm_a_recall_at_5": round(r5, 4),
            "arm_a_mrr": round(mrr, 4),
            "arm_b_evidence_hit_rate": round(b_ev, 4),
            "arm_b_single_line_exact_hit_rate": round(b_sl, 4),
            "arm_b_window_combined_hit_rate": round(b_wc, 4),
            "arm_b_strict_grounded_hit_rate": round(b_sl, 4),
            "evidence_hit_gain": round(a_ev - b_ev, 4),
            "single_line_exact_gain": round(a_sl - b_sl, 4),
            "window_combined_gain": round(a_wc - b_wc, 4),
            "strict_grounded_gain": round(a_sl - b_sl, 4),
            "arm_a_avg_chars": round(avg_c, 1),
        }

    supp_summaries: list[dict[str, Any]] = []
    for st in supplementary_timelines:
        s_suite = generate_courtroom_qa_suite(st, min_questions=20, max_questions=60, eval_at_step=st.total_steps)
        s_ret = HybridNarrativeBM25Retriever(
            st.entries,
            beats=st.beats,
            entity_phrases=st.entity_phrases,
            max_step=st.total_steps,
        )
        s_rec_lo = max(1, st.total_steps - max(1, int(arm_b_recent_steps)) + 1)
        s_rec_lines = [
            {"index": e.index, "step_index": e.step_index, "speaker": e.speaker, "text": e.text}
            for e in st.entries
            if s_rec_lo <= e.step_index <= st.total_steps
        ]
        s_a_sl = 0
        s_b_sl = 0
        s_a_wc = 0
        s_b_wc = 0
        for sq in s_suite["questions"]:
            sr = s_ret.search(str(sq["retrieval_query"]), limit=arm_a_top_k, context_radius=arm_a_context_radius)
            if any(_evaluate_window_hit(h.get("lines") or (), sq)["single_line_exact_hit"] for h in sr["hits"]):
                s_a_sl += 1
            if any(_evaluate_window_hit(h.get("lines") or (), sq)["window_combined_hit"] for h in sr["hits"]):
                s_a_wc += 1
            sb = _evaluate_window_hit(s_rec_lines, sq)
            if sb["single_line_exact_hit"]:
                s_b_sl += 1
            if sb["window_combined_hit"]:
                s_b_wc += 1
        qn = max(1, len(s_suite["questions"]))
        supp_summaries.append(
            {
                "run_id": st.run_id,
                "total_steps": st.total_steps,
                "timeline_entries": len(st.entries),
                "questions": len(s_suite["questions"]),
                "arm_a_single_line_exact_hit_rate": round(s_a_sl / qn, 4),
                "arm_b_single_line_exact_hit_rate": round(s_b_sl / qn, 4),
                "single_line_exact_gain": round((s_a_sl - s_b_sl) / qn, 4),
                "arm_a_window_combined_hit_rate": round(s_a_wc / qn, 4),
                "arm_b_window_combined_hit_rate": round(s_b_wc / qn, 4),
                "window_combined_gain": round((s_a_wc - s_b_wc) / qn, 4),
                "arm_a_strict_grounded_hit_rate": round(s_a_sl / qn, 4),
                "arm_b_strict_grounded_hit_rate": round(s_b_sl / qn, 4),
                "strict_grounded_gain": round((s_a_sl - s_b_sl) / qn, 4),
            }
        )

    return {
        "schemaVersion": "v4_7_retrieval_ab_report.v1",
        "run_id": timeline.run_id,
        "total_steps": timeline.total_steps,
        "eval_at_step": eval_step,
        "arm_a_config": {
            "name": "full_timeline_bm25_cjk_bigram_micro_window",
            "top_k": int(arm_a_top_k),
            "context_radius": int(arm_a_context_radius),
            "bm25_k1": 1.5,
            "bm25_b": 0.75,
            "entity_weight": 2.5,
            "numeric_weight": 2.2,
            "cjk_bigram_weight": 0.85,
            "archive_lines_indexed": len(retriever.archive),
            "episodic_beats_indexed": len(retriever.beats),
        },
        "arm_b_config": {
            "name": "naive_recency_sliding_window",
            "recent_steps": int(arm_b_recent_steps),
            "window_step_range": [recency_lo, eval_step],
            "entries_in_window": len(recency_entries),
            "window_chars": len(recency_block),
        },
        "overall": _agg(per_q_results),
        "by_phase": {
            ph: _agg(buckets_phase.get(ph, ()))
            for ph in ("early_investigation", "pre_trial", "courtroom_cross_exam")
        },
        "by_fine_phase": {
            fp: _agg(buckets_fine.get(fp, ()))
            for fp in (
                "early_investigation",
                "pre_trial",
                "courtroom_reasoning",
                "courtroom_evidence_presentation",
            )
        },
        "by_category": {
            cat: _agg(rows)
            for cat, rows in sorted(buckets_cat.items())
        },
        "supplementary_runs": supp_summaries,
        "per_question": per_q_results,
    }


# ---------------------------------------------------------------------------
# Component 5: V4.7 v3.2 High-Value Trajectory & Heading-Symmetric DPO Harvester
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(65536)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _detect_multi_choice_elements(
    obs_before: dict[str, Any],
    chosen_action: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Detect genuine vertically stacked interactive choice options (`>= 2`) via 2D geometry (`I2 = 0`).

    Excludes evidence inspection panels (`1/1` / detail prompts) and scattered OCR text blocks by requiring:
    - Elements in `zone == "choices"` in the central band (`0.15*H <= cy <= 0.65*H`),
    - Aligned X-centers (`max_cx - min_cx <= 0.08*W`), similar box dimensions (`<= 1.65x`),
    - Uniform vertical step spacing (`1.1*avg_h <= dy <= 5.0*avg_h`),
    - And when `chosen_action` is a pixel click, the click lands inside one of the aligned choice bboxes.
    """
    vis_all = " ".join(
        str(b.get("text") or "") for b in (obs_before.get("visibleTextBlocks") or ()) if isinstance(b, dict)
    )
    if any(mk in vis_all for mk in ("1/1", "点击以查看详情", "点击查看详情", "保存档案")):
        return []

    vp = obs_before.get("viewport") or {}
    vw = max(1, int(vp.get("width") or 1280))
    vh = max(1, int(vp.get("height") or 720))
    elems = [e for e in (obs_before.get("elements") or ()) if isinstance(e, dict) and not e.get("disabled")]
    cands: list[tuple[float, float, float, float, dict[str, Any]]] = []
    for e in elems:
        zone = str(e.get("zone") or "").strip().lower()
        name = _norm_ws(str(e.get("name") or ""))
        bbox = e.get("bbox") if isinstance(e.get("bbox"), dict) else None
        if not bbox or not name or zone != "choices":
            continue
        bw = float(bbox.get("width") or 0)
        bh = float(bbox.get("height") or 0)
        cx = float(bbox.get("x") or 0) + bw / 2.0
        cy = float(bbox.get("y") or 0) + bh / 2.0
        if (0.15 * vh <= cy <= 0.65 * vh) and (14.0 <= bh <= 90.0) and (40.0 <= bw <= 0.45 * vw) and (2 <= len(name) <= 20):
            cands.append((cx, cy, bw, bh, e))
    if len(cands) < 2:
        return []

    # Cluster into vertically aligned columns sharing cx within 0.08*vw
    cands.sort(key=lambda item: item[1])
    best_group: list[tuple[float, float, float, float, dict[str, Any]]] = []
    for seed in cands:
        grp = [
            it
            for it in cands
            if abs(it[0] - seed[0]) <= 0.08 * vw
            and (max(it[2], seed[2]) / max(1.0, min(it[2], seed[2]))) <= 1.65
            and (max(it[3], seed[3]) / max(1.0, min(it[3], seed[3]))) <= 1.65
        ]
        if len(grp) < 2:
            continue
        grp.sort(key=lambda item: item[1])
        avg_h = sum(it[3] for it in grp) / len(grp)
        dys = [grp[i + 1][1] - grp[i][1] for i in range(len(grp) - 1)]
        if all(1.1 * avg_h <= dy <= 5.0 * avg_h for dy in dys):
            if len(grp) > len(best_group):
                best_group = grp
    if len(best_group) < 2:
        return []

    group_elems = [it[4] for it in best_group]
    if isinstance(chosen_action, dict) and chosen_action.get("op") == "click":
        if "x" in chosen_action and "y" in chosen_action:
            ax = float(chosen_action["x"])
            ay = float(chosen_action["y"])
            # P1-6: Strict unpadded in-bbox containment ONLY (zero 18x14px out-of-box expansion!)
            hit_any = any(
                _point_in_bbox(ax, ay, e["bbox"], pad_x=0.0, pad_y=0.0)
                for e in group_elems
            )
            if not hit_any:
                return []
        elif "ref" in chosen_action:
            if str(chosen_action["ref"]) not in {str(e.get("ref") or "") for e in group_elems}:
                return []
    return group_elems


def _format_exact_action_brief(action: dict[str, Any]) -> str:
    op = str(action.get("op") or "").strip().lower()
    if op == "click" and "x" in action and "y" in action:
        return f"click ({int(action['x'])},{int(action['y'])})"
    if op == "click" and action.get("ref"):
        return f"click ref={action['ref']}"
    if op == "wait":
        return f"wait {int(action.get('ms') or 1500)}ms"
    return extract_turn_action_signature(action)


def _clean_raw_thought_for_deep_think(raw_thought: str) -> str:
    txt = str(raw_thought or "").strip()
    if not txt:
        return ""
    # Drop synthetic 3-bullet headers from earlier model traces so they are not nested inside new headings
    lines: list[str] = []
    seen: set[str] = set()
    for ln in txt.splitlines():
        c = re.sub(r"^\s*(?:[1-9]\)\s*)?(?:Visual/Diff|Check|Decision|Verify)\s*:\s*", "", ln, flags=re.I).strip()
        if c and c.lower() not in seen:
            seen.add(c.lower())
            lines.append(c)
    return " ".join(lines).strip()


def _extract_clean_facts_excerpt(wm_digest: str, max_chars: int = 180) -> str:
    """Extract grounded `Tracked Memory Facts` lines from `workingMemoryDigest` (skipping MRS rules)."""
    lines: list[str] = []
    in_facts = False
    for ln in str(wm_digest or "").splitlines():
        st = ln.strip()
        if st == "Tracked Memory Facts:":
            in_facts = True
            continue
        if st.startswith("[") or (ln and not ln[0].isspace() and st.endswith(":")):
            in_facts = False
        if in_facts and st.startswith("- "):
            lines.append(st[2:].strip())
    if lines:
        return "; ".join(lines[:3])[:max_chars]
    return ""


def _is_clean_one_shot_panel_dismissal(
    turn: dict[str, Any],
    next_turn: dict[str, Any] | None,
) -> bool:
    """Detect single-shot modal/panel close clicks (`uiChanged=True`) returning to active dialogue."""
    if not turn.get("dispatched") or not turn.get("uiChanged"):
        return False
    act = _extract_action_dict(turn.get("chosenPayload") if isinstance(turn.get("chosenPayload"), dict) else turn)
    if not isinstance(act, dict) or act.get("op") != "click":
        return False
    obs_b = turn.get("observationBefore") or {}
    vp = obs_b.get("viewport") or {}
    vw = max(1, int(vp.get("width") or 1280))
    vh = max(1, int(vp.get("height") or 720))
    x = act.get("x")
    y = act.get("y")
    is_top_right_close = (
        isinstance(x, (int, float))
        and isinstance(y, (int, float))
        and float(x) >= 0.90 * vw
        and float(y) <= 0.12 * vh
    )
    rat = str(turn.get("chosenRationale") or "").lower()
    has_close_rationale = any(tok in rat for tok in _GENERIC_CLOSE_CUE_TOKENS)
    if not (is_top_right_close or has_close_rationale):
        return False
    # Check panel-like text before & dialogue return / surface change after
    vis_b = " ".join(
        str(b.get("text") or "") for b in (obs_b.get("visibleTextBlocks") or ()) if isinstance(b, dict)
    )
    panel_before = any(mk in vis_b for mk in _GENERIC_PANEL_EXHAUSTED_MARKERS) or len(vis_b) >= 20
    if not panel_before:
        return False
    if next_turn is not None:
        obs_n = next_turn.get("observationBefore") or {}
        if obs_n.get("surfaceHash") and obs_n.get("surfaceHash") == obs_b.get("surfaceHash"):
            return False
    return True


def _check_dpo_heading_and_think_parity(row: dict[str, Any]) -> tuple[bool, bool]:
    """Return `(think_parity_ok, heading_parity_ok)` matching V4.6 ironclad DPO audit."""
    msgs = row.get("messages") or []
    ast = str(msgs[2].get("content") or "") if len(msgs) >= 3 else ""
    rej = str(row.get("rejected_response") or "").strip()
    if not rej or rej == ast.strip():
        return False, False
    m_ch = _THINK_RE.search(ast)
    m_rj = _THINK_RE.search(rej)
    ch_has = bool(m_ch and m_ch.group(1).strip())
    rj_has = bool(m_rj and m_rj.group(1).strip())
    rj_any = ("<think>" in rej.lower()) or ("</think>" in rej.lower())
    think_ok = rj_has if ch_has else (not rj_any)
    if not think_ok:
        return False, False
    if not ch_has:
        return True, True
    ch_hdrs = [h.strip().lower() for h in _NUMBERED_HEADING_RE.findall(m_ch.group(1))]
    rj_hdrs = [h.strip().lower() for h in _NUMBERED_HEADING_RE.findall(m_rj.group(1))]
    hdr_ok = not ((ch_hdrs or rj_hdrs) and ch_hdrs != rj_hdrs)
    return True, hdr_ok


def _point_in_bbox(px: float, py: float, bbox: dict[str, Any], *, pad_x: float = 0.0, pad_y: float = 0.0) -> bool:
    bx = float(bbox.get("x") or 0.0)
    by = float(bbox.get("y") or 0.0)
    bw = float(bbox.get("width") or 0.0)
    bh = float(bbox.get("height") or 0.0)
    return (bx - pad_x <= px <= bx + bw + pad_x) and (by - pad_y <= py <= by + bh + pad_y)


def _bboxes_overlap(b1: dict[str, Any], b2: dict[str, Any], *, pad: float = 0.0) -> bool:
    """Closed-interval bbox overlap check: touching edges (or gap <= pad) count as overlapping (`P1-6`)."""
    x1a, y1a = float(b1.get("x") or 0.0), float(b1.get("y") or 0.0)
    x1b, y1b = x1a + float(b1.get("width") or 0.0), y1a + float(b1.get("height") or 0.0)
    x2a, y2a = float(b2.get("x") or 0.0), float(b2.get("y") or 0.0)
    x2b, y2b = x2a + float(b2.get("width") or 0.0), y2a + float(b2.get("height") or 0.0)
    return not (
        x1b < x2a - pad
        or x2b < x1a - pad
        or y1b < y2a - pad
        or y2b < y1a - pad
    )


def _select_disjoint_distractor_choice(
    choices: Sequence[dict[str, Any]],
    chosen_action: dict[str, Any],
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Identify `(chosen_choice, strictly_disjoint_distractor)` with strict unpadded in-bbox chosen match & closed-interval non-overlap (`P1-6`)."""
    if not choices or not isinstance(chosen_action, dict) or chosen_action.get("op") != "click":
        return None, None
    chosen_choice: dict[str, Any] | None = None
    if "x" in chosen_action and "y" in chosen_action:
        cx = float(chosen_action["x"])
        cy = float(chosen_action["y"])
        # Strict unpadded containment ONLY (zero 18x14px expansion; ambiguous or out-of-box clicks fail closed!)
        matched = [
            ch
            for ch in choices
            if isinstance(ch.get("bbox"), dict) and _point_in_bbox(cx, cy, ch["bbox"], pad_x=0.0, pad_y=0.0)
        ]
        if len(matched) == 1:
            chosen_choice = matched[0]
        else:
            return None, None
    elif chosen_action.get("ref"):
        ref_str = str(chosen_action["ref"])
        for ch in choices:
            if str(ch.get("ref") or "") == ref_str:
                chosen_choice = ch
                break

    if chosen_choice is None or not isinstance(chosen_choice.get("bbox"), dict):
        return None, None
    chosen_bb = chosen_choice["bbox"]

    for other in choices:
        if other is chosen_choice:
            continue
        obb = other.get("bbox")
        if not isinstance(obb, dict):
            continue
        # Closed-interval non-overlap: touching edges (`[200,240]` vs `[240,280]`) OR gap <= 2px are REJECTED!
        if _bboxes_overlap(chosen_bb, obb, pad=2.0):
            continue
        dcx = float(obb["x"]) + float(obb["width"]) / 2.0
        dcy = float(obb["y"]) + float(obb["height"]) / 2.0
        if not _point_in_bbox(dcx, dcy, obb, pad_x=0.0, pad_y=0.0):
            continue
        # Strict disjointness: distractor center MUST NOT lie inside `chosen_choice` bbox (with margin)
        if _point_in_bbox(dcx, dcy, chosen_bb, pad_x=2.0, pad_y=2.0):
            continue
        if "x" in chosen_action and "y" in chosen_action:
            if _point_in_bbox(float(chosen_action["x"]), float(chosen_action["y"]), obb, pad_x=2.0, pad_y=2.0):
                continue
        return chosen_choice, other
    return chosen_choice, None


def _build_symmetric_neutral_think_and_rationale(
    *,
    kind: str,
    obs_summary: str,
    candidate_summary: str,
    memory_summary: str,
    target_desc: str,
) -> tuple[str, str]:
    """Single parameterized isomorphic template shared identically by chosen & rejected (zero `is_chosen` branch -> zero template shortcuts, `P1-5`)."""
    obs_snip = _compact_cjk_spaces(obs_summary)[:96] or "当前交互界面已就绪。"
    cand_snip = _compact_cjk_spaces(candidate_summary)[:84] or obs_snip
    mem_snip = _compact_cjk_spaces(memory_summary)[:96] or "当前无额外长期记忆条目。"
    tgt = _compact_cjk_spaces(target_desc)[:56] or "当前目标操作"

    if kind == "multi_choice":
        b1 = f"1) Scene & Evidence Check: 当前界面展示多个候选项（{cand_snip}），需结合已记录线索确认目标条目。"
        b2 = f"2) Memory & Candidate Check: 对照记忆摘要（{mem_snip}）核对候选项后，选定“{tgt}”作为本步目标。"
        b3 = f"3) Decision & Verification: 执行 {tgt} 并观察后续状态变化。"
        rat = f"对照当前界面与已记录摘要，执行 {tgt} 推进当前环节。"
        return f"{b1}\n{b2}\n{b3}", rat

    # Single unified panel-action template (identical structure, identical memory digest slot, varying ONLY in `{tgt}`)
    b1 = f"1) Cost & Legality Check: 当前处于信息面板视图（{obs_snip}），需评估本步操作对当前流程的实际效用。"
    b2 = f"2) Board & Threshold Evaluation: 结合已记录摘要（{mem_snip}）评估当前面板状态，选定“{tgt}”作为本步执行方案。"
    b3 = f"3) Action Verification: 执行 {tgt} 并观察界面后续状态变化。"
    rat = f"评估当前面板状态后执行 {tgt} 处理本步界面。"
    return f"{b1}\n{b2}\n{b3}", rat


def harvest_v47_courtroom_candidates(
    run_dir: Path | str,
    out_jsonl_path: Path | str,
    *,
    scenario_id: str | None = None,
    max_sft_candidates: int = 96,
    max_dpo_candidates: int = 24,
) -> dict[str, Any]:
    """Harvest verified zero-illegal-loop (`illegalActionLoops == 0` fail-closed) `v3.2` SFT + symmetric DPO candidates (`P0-2`, `P1-5`, `P1-6`)."""
    root = Path(run_dir)
    out_p = Path(out_jsonl_path)
    out_dir = out_p.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    turns, sc_dir, sc_id, session_id, game_id = _load_active_raw_turns(root, scenario_id=scenario_id)

    # P0-2: Strict fail-closed `illegalActionLoops == 0` gate (zero bypass, zero default-to-0 fallback!)
    match_summary_path = sc_dir / "match-summary.json"
    if not match_summary_path.is_file():
        raise ValueError(
            f"Missing match-summary.json at {match_summary_path}; refusing unverified V4.7 positive harvest (fail-closed)."
        )
    try:
        match_summary = json.loads(match_summary_path.read_text(encoding="utf-8", errors="replace"))
    except ValueError as exc:
        raise ValueError(f"Malformed match-summary.json at {match_summary_path}: {exc}") from exc
    if not isinstance(match_summary, dict) or "illegalActionLoops" not in match_summary:
        raise ValueError(
            f"Missing required field 'illegalActionLoops' in {match_summary_path}; refusing unverified V4.7 positive harvest."
        )
    raw_illegal_loops = match_summary.get("illegalActionLoops")
    if type(raw_illegal_loops) is not int or raw_illegal_loops != 0:
        raise ValueError(
            f"Run {root.name}/{sc_id} has illegalActionLoops={raw_illegal_loops!r} (required exact int 0); refusing clean V4.7 positive harvest."
        )
    illegal_loops = 0

    total_steps = max((int(t.get("stepIndex") or 0) for t in turns), default=len(turns))
    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []
    stats: Counter[str] = Counter()
    seen_sft_sigs: set[tuple[int, str]] = set()

    # Classify candidate turns by structural value (priority 1: multi-choice breakthrough, priority 2: clean one-shot popup close, priority 3: tier2/canonical progress)
    prioritized: list[tuple[int, str, int, dict[str, Any], dict[str, Any] | None, list[dict[str, Any]]]] = []
    for idx, turn in enumerate(turns):
        if not turn.get("dispatched") or not turn.get("uiChanged"):
            stats["skipped_not_dispatched_or_no_change"] += 1
            continue
        next_t = turns[idx + 1] if idx + 1 < len(turns) else None
        obs_b = turn.get("observationBefore") or {}
        prog = str(turn.get("progressClassification") or "").strip().lower()
        turn_act = _extract_action_dict(turn.get("chosenPayload") if isinstance(turn.get("chosenPayload"), dict) else turn)
        choices = _detect_multi_choice_elements(obs_b, turn_act)
        is_choice = len(choices) >= 2 and prog == "canonical_progress"
        is_dismiss = _is_clean_one_shot_panel_dismissal(turn, next_t)
        is_tier2_prog = bool(turn.get("enableThinking")) and prog == "canonical_progress"
        is_tier1_prog = (not turn.get("enableThinking")) and prog == "canonical_progress"

        if is_choice:
            prioritized.append((1, "multi_choice_deduction_breakthrough", idx, turn, next_t, choices))
        elif is_dismiss:
            prioritized.append((2, "clean_one_shot_panel_dismissal", idx, turn, next_t, choices))
        elif is_tier2_prog:
            prioritized.append((3, "tier2_canonical_progress", idx, turn, next_t, choices))
        elif is_tier1_prog:
            prioritized.append((4, "tier1_canonical_progress", idx, turn, next_t, choices))

    prioritized.sort(key=lambda x: (x[0], int(x[3].get("stepIndex") or 0)))

    # Keep all priority 1..3 + stride-sampled priority 4 to maintain concise high-value balance
    selected_items: list[tuple[int, str, int, dict[str, Any], dict[str, Any] | None, list[dict[str, Any]]]] = []
    p4_items = [x for x in prioritized if x[0] == 4]
    p123_items = [x for x in prioritized if x[0] < 4]
    selected_items.extend(p123_items)
    rem_slots = max(0, max_sft_candidates - len(selected_items))
    if rem_slots > 0 and p4_items:
        stride = max(1, len(p4_items) // rem_slots)
        selected_items.extend(p4_items[::stride][:rem_slots])
    selected_items = selected_items[:max_sft_candidates]

    for prio, subkind, idx, turn, next_t, choices in selected_items:
        step_idx = int(turn.get("stepIndex") or (idx + 1))
        macro_phase, fine_phase = _assign_phases(step_idx, total_steps)
        exec_action = _extract_action_dict(turn.get("chosenPayload") if isinstance(turn.get("chosenPayload"), dict) else turn)
        if not exec_action or not exec_action.get("op"):
            stats["skipped_missing_action"] += 1
            continue

        use_think = prio in (1, 2, 3) or bool(turn.get("enableThinking"))
        ctx = _render_turn_v32_context(
            turn=turn,
            run_dir=root,
            sc_dir=sc_dir,
            out_dir=out_dir,
            run_id=root.name,
            sc_id=sc_id,
            expect_think=use_think,
            enable_dual_frame=False,
            strip_mrs_directives=True,
        )
        if ctx is None:
            stats["skipped_missing_image"] += 1
            continue

        # Normalize ref action vs pixel action cleanly against valid actionable refs
        act_clean = dict(exec_action)
        if act_clean.get("op") == "click" and "ref" in act_clean:
            if ctx["actionable_refs"] and str(act_clean["ref"]) not in set(ctx["actionable_refs"]):
                stats["skipped_invalid_ref"] += 1
                continue

        rat = _norm_ws(str(turn.get("chosenRationale") or ""))
        if not rat:
            rat = f"执行已验证的推进操作（{_format_exact_action_brief(act_clean)}）。"
        if len(rat) > 160:
            rat = rat[:159].rstrip() + "…"

        raw_notes = [n for n in (turn.get("memoryNotesWritten") or ()) if isinstance(n, dict)]
        clean_notes, _ = sanitize_memory_notes_transient_refs(
            raw_notes,
            element_names_by_ref=ctx["elem_map"] if not ctx["is_pixel"] else None,
            allowed_episode_place_ids=ctx["grounded_places"],
        )
        obs_b = turn.get("observationBefore") or {}
        vis_snips = [
            _compact_cjk_spaces(str(b.get("text") or ""))
            for b in (obs_b.get("visibleTextBlocks") or ())
            if isinstance(b, dict) and str(b.get("text") or "").strip()
        ]
        obs_summary = " | ".join(vis_snips[:3])[:180]
        act_brief = _format_exact_action_brief(act_clean)
        cand_desc = "、".join(str(c.get("name") or "") for c in choices[:4]) if choices else obs_summary[:100]
        clean_mem = _extract_clean_facts_excerpt(str(turn.get("workingMemoryDigest") or "")) or "当前无额外长期记忆条目。"

        chosen_choice_elem: dict[str, Any] | None = None
        disjoint_distractor: dict[str, Any] | None = None
        if prio == 1 and len(choices) >= 2:
            chosen_choice_elem, disjoint_distractor = _select_disjoint_distractor_choice(choices, act_clean)
        chosen_lbl = _compact_cjk_spaces(str((chosen_choice_elem or {}).get("name") or ""))[:28]
        chosen_target_desc = f"{chosen_lbl} [{act_brief}]" if (prio == 1 and chosen_lbl) else act_brief

        if use_think:
            if prio in (1, 2):
                sym_kind = "multi_choice" if prio == 1 else "panel_dismissal"
                th, sym_rat = _build_symmetric_neutral_think_and_rationale(
                    kind=sym_kind,
                    obs_summary=obs_summary,
                    candidate_summary=cand_desc,
                    memory_summary=clean_mem,
                    target_desc=chosen_target_desc,
                )
                dec_rat = sym_rat
            else:
                th = compress_concise_think(
                    _clean_raw_thought_for_deep_think(str(turn.get("chosenThought") or "")),
                    rat,
                    obs_hint=obs_summary or "Current screen state and visible controls inspected.",
                    strategy_hint="Execute verified progression action while avoiding redundant panel loops.",
                    action_summary=act_brief,
                )
                dec_rat = rat
            dec = {
                "mode": "act",
                "action": act_clean,
                "goalStatus": "in_progress",
                "rationale": dec_rat,
                "memoryNotes": clean_notes,
            }
            js = json.dumps(dec, ensure_ascii=False, separators=(",", ":"))
            reply_txt = f"<think>\n{th}\n</think>\n{js}"
        else:
            dec = {
                "mode": "act",
                "action": act_clean,
                "goalStatus": "in_progress",
                "rationale": rat,
                "memoryNotes": clean_notes,
            }
            js = json.dumps(dec, ensure_ascii=False, separators=(",", ":"))
            reply_txt = js

        vr = validate_atomic_sft_reply(
            reply_txt,
            valid_refs=ctx["actionable_refs"] if not ctx["is_pixel"] else None,
            expect_think=use_think,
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
            stats[f"skipped_sft_val:{str(vr.get('error') or 'err')[:32]}"] += 1
            continue

        img_shas = [_sha256_file(out_dir / rel) for rel in ctx["images"] if (out_dir / rel).is_file()]
        sft_cat = f"tier2_{ctx['surface_mode']}" if use_think else f"tier1_{ctx['surface_mode']}"
        sft_row = _make_sample(
            system_prompt=ctx["sys_prompt"],
            user_text=ctx["user_text"],
            assistant_reply=reply_txt,
            images=ctx["images"],
            meta={
                "stage": "atomic_v4_7_courtroom_candidates",
                "source": "courtroom_qa_harvester",
                "prompt_format_version": "v3.2",
                "diagnostic_policy": "advisory_progress",
                "category": sft_cat,
                "tier": "tier2_escalated" if use_think else "tier1_direct",
                "subkind": subkind,
                "phase": macro_phase,
                "fine_phase": fine_phase,
                "surface": ctx["surface_mode"],
                "coord_space": "pixel",
                "viewport": list(ctx["viewport"]),
                "game_id": game_id,
                "run_id": root.name,
                "scenario_id": sc_id,
                "step_index": step_idx,
                "illegal_action_loops_in_run": illegal_loops,
                "think_chars": vr["think_chars"],
                "valid_refs": ctx["actionable_refs"] if not ctx["is_pixel"] else None,
                "visible_refs": ctx["visible_refs"] if not ctx["is_pixel"] else None,
                "allowed_capabilities": ctx["allowed_caps"],
                "element_names_by_ref": ctx["elem_map"] if not ctx["is_pixel"] else None,
                "group_key": f"v47:{root.name}:{sc_id}",
            },
        )
        sft_row = _ensure_canonical_sample_id(sft_row, img_shas)
        m26_ok = audit_atomic_sample_m2_6(sft_row, expect_dpo=False).get("ok")
        tier_ok = check_tier_category_think_conflict(sft_row).get("ok")
        if not m26_ok or not tier_ok:
            stats["skipped_sft_m26_or_tier"] += 1
            continue

        sig_k = (step_idx, act_brief)
        if sig_k not in seen_sft_sigs:
            seen_sft_sigs.add(sig_k)
            sft_rows.append(sft_row)
            stats[f"emitted_sft:{subkind}"] += 1

        # Build strictly symmetric, zero-shortcut Tier-2 DPO pairs (`P1-5`, `P1-6`)
        if prio in (1, 2) and use_think and len(dpo_rows) < max_dpo_candidates:
            rej_action: dict[str, Any] | None = None
            rej_target_lbl = ""
            rej_subkind = ""
            if prio == 1:
                # P1-6: Strictly require a disjoint distractor option whose bbox does NOT overlap `chosen_choice_elem`
                # and whose center lies strictly outside `chosen_choice_elem['bbox']`!
                if disjoint_distractor is not None and chosen_choice_elem is not None:
                    bb = disjoint_distractor["bbox"]
                    dcx = int(round(float(bb["x"]) + float(bb["width"]) / 2.0))
                    dcy = int(round(float(bb["y"]) + float(bb["height"]) / 2.0))
                    if not _point_in_bbox(dcx, dcy, chosen_choice_elem["bbox"], pad_x=2.0, pad_y=2.0):
                        rej_action = {"op": "click", "x": dcx, "y": dcy}
                        rej_target_lbl = str(disjoint_distractor.get("name") or f"({dcx},{dcy})")
                        rej_subkind = "multi_choice_verified_vs_distractor_dpo"
                if rej_action is None:
                    stats["skipped_dpo_no_disjoint_distractor"] += 1
                    continue
            else:
                rej_action = {"op": "wait", "ms": 1500}
                rej_target_lbl = "wait 1500ms"
                rej_subkind = "one_shot_dismissal_vs_hesitation_dpo"

            rej_brief = _format_exact_action_brief(rej_action)
            sym_kind = "multi_choice" if prio == 1 else "panel_dismissal"
            rej_lbl_clean = _compact_cjk_spaces(rej_target_lbl)[:28]
            rej_target_desc = f"{rej_lbl_clean} [{rej_brief}]" if (prio == 1 and rej_lbl_clean) else rej_brief
            rej_th, rej_rat = _build_symmetric_neutral_think_and_rationale(
                kind=sym_kind,
                obs_summary=obs_summary,
                candidate_summary=cand_desc,
                memory_summary=clean_mem,
                target_desc=rej_target_desc,
            )
            rej_dec = {
                "mode": "act",
                "action": rej_action,
                "goalStatus": "in_progress",
                "rationale": rej_rat,
                "memoryNotes": [],
            }
            rej_reply = f"<think>\n{rej_th}\n</think>\n" + json.dumps(rej_dec, ensure_ascii=False, separators=(",", ":"))
            dpo_row = {
                "messages": [
                    {"role": "system", "content": ctx["sys_prompt"]},
                    {"role": "user", "content": ctx["user_text"]},
                    {"role": "assistant", "content": reply_txt},
                ],
                "rejected_response": rej_reply,
                "images": list(ctx["images"]),
                "dpo_meta": {
                    "stage": "atomic_v4_7_courtroom_candidates_dpo",
                    "source": "courtroom_qa_harvester",
                    "prompt_format_version": "v3.2",
                    "diagnostic_policy": "advisory_progress",
                    "category": f"tier2_{ctx['surface_mode']}",
                    "tier": "tier2_escalated",
                    "subkind": rej_subkind,
                    "dpo_kind": rej_subkind,
                    "require_think_parity": True,
                    "phase": macro_phase,
                    "fine_phase": fine_phase,
                    "surface": ctx["surface_mode"],
                    "coord_space": "pixel",
                    "viewport": list(ctx["viewport"]),
                    "game_id": game_id,
                    "run_id": root.name,
                    "scenario_id": sc_id,
                    "step_index": step_idx,
                    "illegal_action_loops_in_run": illegal_loops,
                    "valid_refs": ctx["actionable_refs"] if not ctx["is_pixel"] else None,
                    "visible_refs": ctx["visible_refs"] if not ctx["is_pixel"] else None,
                    "allowed_capabilities": ctx["allowed_caps"],
                    "element_names_by_ref": ctx["elem_map"] if not ctx["is_pixel"] else None,
                    "group_key": f"v47:{root.name}:{sc_id}",
                },
            }
            dpo_row = _ensure_canonical_sample_id(dpo_row, img_shas)
            th_ok, hdr_ok = _check_dpo_heading_and_think_parity(dpo_row)
            m26_dpo_ok = audit_atomic_sample_m2_6(dpo_row, expect_dpo=True).get("ok")
            tier_dpo_ok = check_tier_category_think_conflict(dpo_row).get("ok")
            if th_ok and hdr_ok and m26_dpo_ok and tier_dpo_ok:
                dpo_rows.append(dpo_row)
                stats[f"emitted_dpo:{rej_subkind}"] += 1
            else:
                stats["skipped_dpo_gate"] += 1

    # Write combined verified candidate JSONL (SFT + heading-symmetric DPO, 100% M2-6 & sample_id gated)
    all_rows = [*sft_rows, *dpo_rows]
    with out_p.open("w", encoding="utf-8") as fh:
        for r in all_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Independent post-write audit over emitted JSONL
    m26_fail = 0
    tier_fail = 0
    hdr_mm = 0
    think_mm = 0
    miss_top_sid = 0
    for r in all_rows:
        is_dpo = "rejected_response" in r
        if not str(r.get("sample_id") or "").strip():
            miss_top_sid += 1
        if not audit_atomic_sample_m2_6(r, expect_dpo=is_dpo).get("ok"):
            m26_fail += 1
        if not check_tier_category_think_conflict(r).get("ok"):
            tier_fail += 1
        if is_dpo:
            th_ok, hd_ok = _check_dpo_heading_and_think_parity(r)
            if not th_ok:
                think_mm += 1
            if not hd_ok:
                hdr_mm += 1

    return {
        "schemaVersion": "v4_7_courtroom_candidates_audit.v1",
        "run_id": root.name,
        "scenario_id": sc_id,
        "illegal_action_loops": illegal_loops,
        "out_jsonl": str(out_p),
        "total_emitted": len(all_rows),
        "sft_emitted": len(sft_rows),
        "dpo_emitted": len(dpo_rows),
        "sft_steps": [int((r.get("sash_meta") or {}).get("step_index") or 0) for r in sft_rows],
        "dpo_steps": [int((r.get("dpo_meta") or {}).get("step_index") or 0) for r in dpo_rows],
        "m2_6_fail": m26_fail,
        "tier_fail": tier_fail,
        "hdr_mm": hdr_mm,
        "think_mm": think_mm,
        "miss_top_sid": miss_top_sid,
        "all_gates_passed": (m26_fail == 0 and tier_fail == 0 and hdr_mm == 0 and think_mm == 0 and miss_top_sid == 0),
        "stats": dict(stats),
    }


# ---------------------------------------------------------------------------
# End-to-end orchestrator & CLI
# ---------------------------------------------------------------------------


def run_v47_courtroom_pipeline(
    *,
    primary_run_dir: Path | str,
    out_dir: Path | str,
    supplementary_run_dirs: Sequence[Path | str] = (),
    min_questions: int = 60,
    max_questions: int = 96,
    eval_at_step: int | None = None,
    arm_a_top_k: int = 5,
    arm_a_context_radius: int = 2,
    arm_b_recent_steps: int = 15,
    max_sft_candidates: int = 96,
    max_dpo_candidates: int = 24,
) -> dict[str, Any]:
    """Run full pure-CPU V4.7 QA suite generation, BM25 A/B retrieval eval, and v3.2 candidate harvest."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    primary_tl = extract_narrative_timeline(primary_run_dir, max_step=eval_at_step)
    supp_tls = [extract_narrative_timeline(d) for d in supplementary_run_dirs if Path(d).is_dir()]

    qa_suite = generate_courtroom_qa_suite(
        primary_tl,
        min_questions=min_questions,
        max_questions=max_questions,
        eval_at_step=eval_at_step,
    )
    qa_path = out_p / "courtroom_360_qa_suite.json"
    qa_path.write_text(json.dumps(qa_suite, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    ab_report = run_retrieval_ab_benchmark(
        primary_tl,
        qa_suite,
        arm_a_top_k=arm_a_top_k,
        arm_a_context_radius=arm_a_context_radius,
        arm_b_recent_steps=arm_b_recent_steps,
        supplementary_timelines=supp_tls,
    )
    ab_path = out_p / "courtroom_360_retrieval_ab_report.json"
    ab_path.write_text(json.dumps(ab_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    cand_path = out_p / "v47_trials_courtroom_candidates.jsonl"
    cand_audit = harvest_v47_courtroom_candidates(
        primary_run_dir,
        cand_path,
        max_sft_candidates=max_sft_candidates,
        max_dpo_candidates=max_dpo_candidates,
    )
    audit_path = out_p / "v47_trials_courtroom_candidates_audit.json"
    audit_path.write_text(json.dumps(cand_audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return {
        "qa_suite_path": str(qa_path),
        "ab_report_path": str(ab_path),
        "candidates_jsonl_path": str(cand_path),
        "candidates_audit_path": str(audit_path),
        "qa_question_count": qa_suite["question_count"],
        "ab_overall": ab_report["overall"],
        "ab_by_phase": ab_report["by_phase"],
        "candidates_audit": cand_audit,
    }


def _cli_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="V4.7 Pure-CPU Long-Horizon Narrative QA Suite, BM25+Bigram A/B Benchmark & v3.2 Candidate Harvester."
    )
    parser.add_argument("--primary-run-dir", required=True, help="Primary long-horizon run directory (read-only).")
    parser.add_argument("--supplementary-run-dir", action="append", default=[], help="Optional supplementary run dirs.")
    parser.add_argument("--out-dir", required=True, help="Output staging directory (e.g. tmp/game-data-flywheel/v4_7_staging).")
    parser.add_argument("--min-questions", type=int, default=60)
    parser.add_argument("--max-questions", type=int, default=96)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--context-radius", type=int, default=2)
    parser.add_argument("--recent-steps", type=int, default=15)
    args = parser.parse_args(list(argv) if argv is not None else None)

    summary = run_v47_courtroom_pipeline(
        primary_run_dir=args.primary_run_dir,
        out_dir=args.out_dir,
        supplementary_run_dirs=args.supplementary_run_dir,
        min_questions=args.min_questions,
        max_questions=args.max_questions,
        arm_a_top_k=args.top_k,
        arm_a_context_radius=args.context_radius,
        arm_b_recent_steps=args.recent_steps,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
