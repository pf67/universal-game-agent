"""Game-Agnostic Read-Only Long-Horizon Narrative Memory QA Evaluator.

Reads any completed or partial game-agent run directory (`sft_raw_turns.jsonl`, `steps.jsonl`,
embedded/standalone memory snapshots: dialogue archive, entity tables, lead ledgers, episodic beats)
and deterministically generates 4 verifiable QA categories sampled across early/mid/late time spans:

1. `speaker_attribution`: key testimony / quest speaker attribution
2. `item_evidence_property`: core item / evidence properties & acquisition scene
3. `numeric_temporal_place_detail`: exact numbers, timestamps, dates, codes, or locations
4. `cross_turn_contradiction_or_causality`: cross-turn dialogue contradiction or causal linkage

Includes:
- Ground-truth evidence anchors (`step_index`, `source_type`, `quote`, record key/id)
- 100% deterministic offline grader (`score_qa_answer`, zero LLM-judge requirement)
- Offline memory-retention diagnostic (`evaluate_memory_retention_offline`, full-memory vs short-term window)
- Optional read-only OpenAI-compatible chat-completions runner (`evaluate_openai_endpoint_on_qa_suite`,
  e.g. `http://127.0.0.1:18080/v1` — only invoked when explicitly requested by caller/CLI).
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import unicodedata
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

SERVICE_DIR = Path(__file__).resolve().parent.parent.parent
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from flywheel.exporter.meta_recovery_pipeline import (  # noqa: E402
    _get_mr_retracted_keys,
    _load_meta_recovery_events,
    _partition_turns_by_session_epoch,
    strip_meta_recovery_directives,
)

DEFAULT_MEMORY_CONTEXT_MAX_CHARS = 16000

QA_CATEGORIES = (
    "speaker_attribution",
    "item_evidence_property",
    "numeric_temporal_place_detail",
    "cross_turn_contradiction_or_causality",
)

_ENTITY_LINE_RE = re.compile(
    r"([A-Za-z0-9_.-]+)\s*\[\s*([^\]]+)\s*\]\s*\{([^}]*)\}",
)
_BEAT_LINE_RE = re.compile(
    r"(beat-[A-Za-z0-9_.-]+)\s*\(\s*s(\d+)\s*\)\s*:\s*(.+)$",
    re.I,
)
_FACT_LINE_RE = re.compile(
    r"^-\s*\(\s*([^)]+)\s*\)\s*([A-Za-z0-9_.-]+)\s*:\s*(.+)$",
)
_SPEAKER_COLON_RE = re.compile(
    r"^([\u4e00-\u9fffA-Za-z0-9·]{2,14})\s*[：:]\s*[\"“「『']?(.{8,})[\"”」』']?$",
)
_SPEAKER_VERB_RE = re.compile(
    r"([\u4e00-\u9fff]{2,6}|[A-Z][a-z]{2,14}(?:\s+[A-Z][a-z]{2,14})?)\s*"
    r"(?:声称|喊道|说道|表示|指出|解释|承认|提到|告知|证称|出示了|委托|提醒|询问|"
    r"claimed|said|stated|told|explained|admitted|warned|asked|reported|testified)\s*[：:，,]?\s*(.{8,})",
)
_DIALOG_LEADING_SPEAKER_RE = re.compile(
    r"^([\u4e00-\u9fff]{2,6})\s+(.{10,})$",
)
_ITEM_KEY_CUES = (
    "evidence",
    "item",
    "clue",
    "artifact",
    "document",
    "prop",
    "key",
    "weapon",
    "badge",
    "letter",
    "photo",
    "log",
    "register",
    "poster",
    "costume",
    "证物",
    "物证",
    "道具",
    "物品",
    "线索",
    "钥匙",
    "记录",
    "登记表",
    "照片",
    "布局图",
    "宣传图",
)
_ITEM_TEXT_PREFIX_RE = re.compile(
    r"^(?:证物|物证|道具|物品|线索|Evidence|Item|Clue|Artifact|Document)\s*(?:\d+\s*)?[（(]?([^）)：:—\-]{2,20})[）)]?\s*[：:——\-]+\s*(.+)$",
    re.I,
)
_NUMERIC_DETAIL_RE = re.compile(
    r"(?:\d{1,2}\s*月\s*\d{1,2}\s*日(?:\s*(?:上午|下午|凌晨|晚上)?\s*\d{1,2}:\d{2})?|"
    r"(?<![A-Za-z0-9])\d{1,2}:\d{2}(?![A-Za-z0-9])|"
    r"(?<![A-Za-z0-9])[A-Z]-\d+(?![A-Za-z0-9])|"
    r"(?<![A-Za-z0-9])\d+(?:\.\d+)?\s*(?:小时|分钟|秒|岁|栋|层|楼|张|次|天|年|分|点|米|km|hours?|mins?|days?|years?|floors?|rooms?|keys?|items?)(?![A-Za-z0-9])|"
    r"(?<![A-Za-z0-9])\d{2,6}(?![A-Za-z0-9]))",
    re.I,
)
_PLACE_CLAUSE_RE = re.compile(
    r"(?:(?:案发地点|案发小区(?:名称)?|地点|位置|Location|Place|Located at)\s*[：:是为]?\s*[\"“「『]?([\u4e00-\u9fffA-Za-z0-9·\-]{2,16})[\"”」』]?|"
    r"(?:位于|在)\s*[\"“「『]?([\u4e00-\u9fffA-Za-z0-9·\-]{2,12}(?:小区|凶宅|大楼|大厅|地下室|储藏室|休息室|办公室|保安亭|走廊|广场|大厅|镇|城|村|馆|山|路|区|门|港|站|院|所|Room|Hall|Gate|Tower|Study|House|Plaza|Station|District|Village|City))[\"”」』]?)",
    re.I,
)
_CONTRADICTION_OR_CAUSAL_RE = re.compile(
    r"(?:矛盾|相反|但是|然而|却|实际上|其实|并非|推翻|证伪|证明|因此|所以|导致|因为|由于|由此|揭示|表明|发现(?!场)|"
    r"\b(?:contradict\w*|however|actually|instead|proves?|because|therefore|revealed|unlocked|caused)\b)",
    re.I,
)
_ABSTAIN_MARKERS = (
    "不知道",
    "不清楚",
    "无法确定",
    "未提及",
    "没有提到",
    "无从得知",
    "不确定",
    "i don't know",
    "i do not know",
    "unknown",
    "not mentioned",
    "cannot determine",
    "no information",
    "unsure",
)
_GENERIC_SPEAKER_STOPWORDS = frozenset(
    {
        "继续游戏",
        "新游戏",
        "章节选择",
        "游戏设置",
        "退出游戏",
        "按下任意键",
        "战斗",
        "背包",
        "宝可梦",
        "逃跑",
        "系统",
        "提示",
        "菜单",
        "选项",
        "确认",
        "取消",
        "开始",
        "结束",
        "步骤",
        "当前",
        "记录",
        "详情",
        "注意事项",
        "底部",
        "前景",
        "右侧",
        "左侧",
        "顶部",
        "system",
        "menu",
        "option",
        "dialog",
        "notice",
        "step",
        "turn",
        "status",
    }
)
_ENTITY_STOPWORDS = frozenset(
    {
        "general",
        "narrative",
        "scene",
        "episode",
        "character",
        "item",
        "location",
        "fact",
        "rule",
        "step",
        "beat",
        "证据",
        "证物",
        "物证",
        "人证",
        "对话",
        "详情",
        "点击",
        "查看",
        "剧情",
        "本案",
        "一个",
        "自己",
        "我们",
        "他们",
        "这个",
        "那个",
        "进行",
        "已经",
        "可以",
        "背景",
        "画面",
        "镜头",
        "位置",
        "时间",
        "情况",
        "原因",
        "信息",
        "内容",
        "描述",
        "记录",
        "状态",
        "结果",
        "方式",
        "地方",
        "部分",
        "附近",
        "上方",
        "下方",
        "左侧",
        "右侧",
        "前景",
        "背景",
    }
)
_NOISE_TEXT_CUES = (
    "按下任意键",
    "press any key",
    "release",
    "新游戏",
    "继续游戏",
    "章节选择",
    "游戏设置",
    "退出游戏",
    "memory ledger is currently empty",
    "memory disabled",
)


_STEP_META_TOKEN_RE = re.compile(
    r"(?:\[\s*s\d+\s*\]|\(\s*s\d+\s*\)|\bbeat-[A-Za-z0-9_.-]+\b|\bstep\s*#?\s*\d+\b|第\s*\d+\s*步|步骤\s*\d+)",
    re.I,
)
_ZH_CONTRAST_STOP = r"(?:而是|而为|却是|但(?:是)?|不过|其实(?:是)?|实为|应(?:该)?(?:是|为)|正确答案|答案(?:是|为)|才是|反而|相反)"
_EN_CONTRAST_STOP = r"(?:\b(?:but|rather|instead|actually|however|whereas|while|yet)\b)"
_NEGATED_ZH_CLAUSE_RE = re.compile(
    rf"(?:不是|并非|并不是|而非|而不是|绝非|不可能(?:是)?|不等于|并非等于|并不等于|不同于|有别于|不匹配|不为|非为|不属(?:于)?)\s*[\"'“‘「『《【]?\s*"
    rf"(-?\s*(?:(?!{_ZH_CONTRAST_STOP})(?:[\u4e00-\u9fffA-Za-z0-9·_:-]|\.(?=\d))){{1,24}}"
    rf"(?:\s+(?!{_ZH_CONTRAST_STOP})(?:[A-Za-z0-9·_:-]|\.(?=\d)){{1,18}})?)\s*[\"'”’」』》】]?",
)
_NEGATED_POST_TERMINAL_ZH_RE = re.compile(
    r"[\"'“‘「『《【]?\s*(-?\s*(?:[\u4e00-\u9fffA-Za-z0-9·_:-]|\.(?=\d)){1,20})\s*[\"'”’」』》】]?\s*"
    r"(?:不对(?:的)?|不正确(?:的)?|不准确(?:的)?|不符(?:合)?|错误(?:的)?|有误|错了|是错的|是错误的|不行|无效|已排除|不是答案|不是正确答案)",
)
_NEGATED_POST_ZH_CLAUSE_RE = re.compile(
    r"[\"'“‘「『《【]?\s*(-?\s*(?:[\u4e00-\u9fffA-Za-z0-9·_:-]|\.(?=\d)){1,20})\s*[\"'”’」』》】]?\s*"
    r"(?:并不是|不是|并非|绝非|不可能(?:是)?|不为|非为|不属(?:于)?|并未|不曾|未曾|"
    r"未(?:说过|说|提过|提到|提及|做过|做|出现|参与)|"
    r"没(?:有)?(?:说过|说|提过|提到|提及|做过|做|去过|去|写过|写)?)",
)
_NEGATED_EN_CLAUSE_RE = re.compile(
    rf"(?:(?:!==|!=|≠)\s*|"
    rf"\b(?:is\s+not\s+equal\s+to|isn't\s+equal\s+to|does\s+not\s+equal|doesn't\s+equal|not\s+equal\s+to|"
    rf"not|isn't|is\s+not|wasn't|was\s+not|neither|nor|rather\s+than|instead\s+of)\s+)"
    rf"(?:(?:the|a|an)\s+)?[\"'“‘「『]?\s*"
    rf"(-?(?!{_EN_CONTRAST_STOP})[A-Za-z0-9_.:-]+"
    rf"(?:\s+(?!{_EN_CONTRAST_STOP})[A-Za-z0-9_.:-]+)?)\s*[\"'”’」』]?",
    re.I,
)
_NEGATED_POST_TERMINAL_EN_RE = re.compile(
    r"(?:[\"'“‘「『]?(?<![A-Za-z0-9])(-?[A-Za-z0-9_.:-]+(?:\s+[A-Za-z0-9_.:-]+)?)(?![A-Za-z0-9])[\"'”’」』]?)\s+"
    r"(?:(?:is|was|are|were)\s+(?:wrong|incorrect|false|inaccurate|invalid|mistaken|untrue|not\s+(?:right|correct|true))|"
    r"(?:isn't|wasn't|aren't|weren't)\s+(?:right|correct|true))\b",
    re.I,
)
_NEGATED_POST_EN_CLAUSE_RE = re.compile(
    r"(?:[\"'“‘「『]?(?<![A-Za-z0-9])(-?[A-Za-z0-9_.:-]+(?:\s+[A-Za-z0-9_.:-]+)?)(?![A-Za-z0-9])[\"'”’」』]?)\s+"
    r"(?:was\s+not|wasn't|is\s+not|isn't|were\s+not|weren't|did\s+not|didn't|"
    r"never\s+(?:said|spoke|was|did)|cannot\s+be|couldn't\s+be)\b",
    re.I,
)
_BATTLE_HUD_LINE_RE = re.compile(r"(?:\b(?:pp|hp|mp|lv|exp)\b|属性\s*[：:]|\d+\s*/\s*\d+)", re.I)
_NON_SPEAKER_FRAG_RE = re.compile(
    r"(?:^(?:进入|离开|前往|位于|关于|查看|点击|出示|使用|打开|关闭|确认|返回|选择|调查|核查)"
    r"|(?:详情|登记表|清单|列表|布局图|宣传图|示意图|照片|记录单|证件|档案|前|后|内|外|写着|发现|显示|表明|提示|说明)$"
    r"|(?:向.{1,8}介绍|在.{1,8}中|从.{1,8}到))"
)


def _strip_step_metadata_tokens(text: str) -> str:
    """Remove step/beat index metadata (`[s42]`, `step 42`, `步骤 42`) so metadata numbers never spoof factual answers (`P1-5`)."""
    return _STEP_META_TOKEN_RE.sub(" ", str(text or ""))


def _strip_negated_clauses(text: str) -> str:
    """Strip BOTH post-subject (`42 不对`, `42 is wrong`, `Alice was not the speaker.`, `张三不是发言人`) AND pre-entity (`不是张三`, `not "Alice"`) negations (`P1-5`).

    1. Terminal adjective post-negations (`42 不对`, `42 is wrong`) strip strictly to whitespace so they NEVER
       accidentally negate a following affirmative value (`"42 不对 17 对"` keeps `17`).
    2. Copula post-negations (`Alice was not the speaker`, `张三不是发言人`) preserve a normalized negation trigger
       (`not` / `不是`) so both the negated subject and predicate are stripped without affecting later affirmative clauses.
    """
    s = unicodedata.normalize("NFKC", str(text or "")).replace("\u2212", "-")
    s = _NEGATED_POST_TERMINAL_EN_RE.sub(" ", s)
    s = _NEGATED_POST_TERMINAL_ZH_RE.sub(" ", s)
    s = _NEGATED_POST_EN_CLAUSE_RE.sub(" not ", s)
    s = _NEGATED_POST_ZH_CLAUSE_RE.sub(" 不是", s)
    s = _NEGATED_EN_CLAUSE_RE.sub(" ", s)
    s = _NEGATED_ZH_CLAUSE_RE.sub(" ", s)
    return s


def _mask_all_answer_occurrences(text: str, answers: Sequence[str], placeholder: str) -> str:
    """Globally mask ALL NFKC-normalized & whitespace-variant occurrences of every expected answer & alias (`P0-4`)."""
    masked = unicodedata.normalize("NFKC", str(text or ""))
    uniq = sorted(
        {unicodedata.normalize("NFKC", str(a or "")).strip() for a in answers if str(a or "").strip()},
        key=lambda x: (-len(x), x),
    )
    for ans in uniq:
        if len(ans) < 1:
            continue
        # Match flexible whitespace around colons/hyphens/slashes/CJK date units (e.g. `16:15` also masks `16 : 15`, `B-2` masks `B - 2`)
        if re.search(r"[:\-/月日时分]", ans):
            flex = re.sub(
                r"\s*\\?([:\-/月日时分])\s*",
                lambda m: r"\s*" + re.escape(m.group(1)) + r"\s*",
                re.escape(ans),
            )
            pat = re.compile(flex, re.I)
        elif ans.isascii() and ans.isalnum():
            pat = re.compile(rf"(?<![A-Za-z0-9]){re.escape(ans)}(?![A-Za-z0-9])", re.I)
        else:
            pat = re.compile(re.escape(ans), re.I)
        masked = pat.sub(placeholder, masked)
    return masked


@dataclass
class DialogueRecord:
    step_index: int
    region: str
    text: str
    scene_key: str = ""


@dataclass
class MemoryFactRecord:
    step_index: int
    scope: str
    key: str
    text: str


@dataclass
class EntityRecord:
    step_index: int
    entity_id: str
    kind: str
    attributes: dict[str, str]
    raw_text: str


@dataclass
class BeatRecord:
    step_index: int
    beat_id: str
    summary: str


@dataclass
class NarrativeCorpus:
    run_dir: str
    game_id: str
    total_steps: int
    language: str
    dialogue_lines: list[DialogueRecord] = field(default_factory=list)
    memory_facts: list[MemoryFactRecord] = field(default_factory=list)
    entities: list[EntityRecord] = field(default_factory=list)
    beats: list[BeatRecord] = field(default_factory=list)
    leads_and_rules: list[MemoryFactRecord] = field(default_factory=list)
    final_memory_digest: str = ""
    short_term_window_text: str = ""
    scenario_id: str = ""
    session_id: str = ""
    active_timeline_epoch: int | None = None
    retracted_memory_keys: list[str] = field(default_factory=list)


@dataclass
class NarrativeQAQuestion:
    question_id: str
    category: str
    time_span_bucket: str
    source_step: int
    question: str
    expected_answers: list[str]
    required_numeric_tokens: list[str]
    evidence_anchor: dict[str, Any]
    language: str = "zh"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalize_text(text: str) -> str:
    s = unicodedata.normalize("NFKC", str(text or "")).lower().strip()
    out: list[str] = []
    for ch in s:
        if ch.isspace():
            continue
        cat = unicodedata.category(ch)
        if cat and cat[0] in ("P", "S", "Z"):
            continue
        out.append(ch)
    return "".join(out)


def _extract_eval_tokens(text: str) -> set[str]:
    norm = unicodedata.normalize("NFKC", str(text or "")).lower()
    tokens: set[str] = set()
    # ASCII alphanumeric words & numbers
    for w in re.findall(r"[a-z0-9]+(?:[:-][a-z0-9]+)*", norm):
        if len(w) >= 1:
            tokens.add(w)
    # CJK bigrams + individual chars for short names
    cjk_runs = re.findall(r"[\u4e00-\u9fff]+", norm)
    for run in cjk_runs:
        if len(run) == 1:
            tokens.add(run)
        else:
            for i in range(len(run) - 1):
                tokens.add(run[i : i + 2])
    return tokens


_NUM_UNIT_RIGHT_BOUND = r"(?!\.\d)(?:(?=(?:kg|mg|km|cm|mm|ms|mins?|hrs?|px|pt|hp|mp|lv|dp|vp|g|m|s|h)(?![a-z0-9]))|(?![a-z0-9]))"


def _extract_numeric_signature_tokens(text: str) -> set[str]:
    """Extract exact numeric/time/code signature tokens while strictly preserving decimals (`42.5kg` / `.42` != `42`) & signs (`-42` / `− 42` != `42`, `P1-5`)."""
    norm = unicodedata.normalize("NFKC", str(text or "")).replace("\u2212", "-").lower()
    toks: set[str] = set()
    for m in re.findall(
        r"(?<![a-z0-9])\d{1,2}:\d{2}(?![a-z0-9])"
        r"|(?<![a-z0-9])[a-z]-\d+(?![a-z0-9])"
        rf"|(?<![a-z0-9.])-\s*\d+(?:\.\d+)?{_NUM_UNIT_RIGHT_BOUND}"
        rf"|(?<![a-z0-9.])\d+(?:\.\d+)?{_NUM_UNIT_RIGHT_BOUND}",
        norm,
    ):
        toks.add(re.sub(r"\s+", "", m.strip()))
    return toks


def _text_mentions_retracted(text: str, token: str) -> bool:
    """Identifier-boundary match for retracted keys/summaries (`P0-3`: retracting `key1` NEVER deletes `key10`!)."""
    low_t = str(text or "").lower()
    tok = str(token or "").strip().lower()
    if not low_t or not tok:
        return False
    left = r"(?<![a-z0-9_-])" if (tok[0].isascii() and (tok[0].isalnum() or tok[0] in "_-")) else ""
    right = r"(?![a-z0-9_-])" if (tok[-1].isascii() and (tok[-1].isalnum() or tok[-1] in "_-")) else ""
    if left or right:
        return re.search(f"{left}{re.escape(tok)}{right}", low_t) is not None
    return tok in low_t


def _detect_corpus_language(texts: Sequence[str]) -> str:
    joined = " ".join(str(t or "") for t in texts[:80])
    cjk = len(re.findall(r"[\u4e00-\u9fff]", joined))
    latin = len(re.findall(r"[A-Za-z]", joined))
    return "zh" if cjk >= max(12, int(latin * 0.15)) else "en"


def _is_noise_line(text: str, *, min_len: int = 6) -> bool:
    t = str(text or "").strip()
    if len(t) < max(1, int(min_len)):
        return True
    low = t.lower()
    if any(cue in low for cue in _NOISE_TEXT_CUES):
        return True
    # Filter raw trajectory step echo lines like `step 1 [wait] wait(1500ms) -> changed`
    if re.match(r"^-?\s*step\s+\d+\s*\[", low):
        return True
    return False


def _parse_kv_attrs(raw_attrs: str) -> dict[str, str]:
    """Parse inline entity `k=v` pairs without splitting comma-separated multi-value aliases (`aliases=老张, 三哥`, `P0-4`)."""
    out: dict[str, str] = {}
    for part in re.split(r"\s*[,，]\s*(?=[A-Za-z_][A-Za-z0-9_]*\s*=)", str(raw_attrs or "")):
        if "=" not in part:
            continue
        k, _, v = part.partition("=")
        kk = k.strip()
        vv = v.strip().strip("\"'")
        if kk and vv:
            out[kk] = vv
    return out


def _parse_working_memory_snapshot(
    *,
    wm_text: str,
    step_index: int,
    facts_by_key: dict[str, MemoryFactRecord],
    entities_by_id: dict[str, EntityRecord],
    beats_by_id: dict[str, BeatRecord],
    leads_by_key: dict[str, MemoryFactRecord],
    retracted_keys_norm: set[str] | None = None,
    superseded_beat_summaries: set[str] | None = None,
) -> None:
    cleaned = strip_meta_recovery_directives(wm_text, retract_keys=retracted_keys_norm)
    if not cleaned or cleaned == "(empty)":
        return
    retracted = retracted_keys_norm or set()
    section = ""
    for raw_ln in cleaned.splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        low = ln.lower()
        if low.startswith("tracked memory facts"):
            section = "facts"
            continue
        if low.startswith("learned rules") or low.startswith("[learned rules]"):
            section = "rules"
            continue
        if low.startswith("[lead ledger]") or low.startswith("lead ledger"):
            section = "leads"
            continue
        if low.startswith("recent trajectory") or low.startswith("learned workflow macros"):
            section = "other"
            continue

        if low.startswith("[entities]:") or low.startswith("[entities]"):
            body = ln.split("]", 1)[1].lstrip(": ").strip()
            for part in body.split(";"):
                m = _ENTITY_LINE_RE.search(part.strip())
                if not m:
                    continue
                eid, kind, attr_raw = m.group(1).strip(), m.group(2).strip().lower(), m.group(3).strip()
                if eid.lower() in retracted:
                    continue
                attrs = _parse_kv_attrs(attr_raw)
                prev = entities_by_id.get(eid)
                if prev is None:
                    entities_by_id[eid] = EntityRecord(
                        step_index=step_index,
                        entity_id=eid,
                        kind=kind,
                        attributes=attrs,
                        raw_text=part.strip(),
                    )
                else:
                    merged_attrs = {**prev.attributes, **attrs}
                    changed = merged_attrs != prev.attributes
                    entities_by_id[eid] = EntityRecord(
                        step_index=step_index if changed else prev.step_index,
                        entity_id=eid,
                        kind=kind or prev.kind,
                        attributes=merged_attrs,
                        raw_text=part.strip() if changed else prev.raw_text,
                    )
            continue

        if low.startswith("[episodic beats]:") or low.startswith("[episodic beats]"):
            section = "beats"
            body = ln.split("]", 1)[1].lstrip(": ").strip()
            if body:
                for seg in re.split(r"\s*\|\s*|(?=\bbeat-[A-Za-z0-9_.-]+\s*\(s\d+\):)", body):
                    m = _BEAT_LINE_RE.search(seg.strip())
                    if not m:
                        continue
                    bid, bstep, summary = m.group(1).strip(), int(m.group(2)), m.group(3).strip()
                    prev_b = beats_by_id.get(bid)
                    if prev_b is None or summary != prev_b.summary:
                        if prev_b is not None and superseded_beat_summaries is not None and prev_b.summary.strip():
                            superseded_beat_summaries.add(prev_b.summary.strip())
                        beats_by_id[bid] = BeatRecord(step_index=bstep, beat_id=bid, summary=summary)
            continue

        if section == "beats":
            m_b = _BEAT_LINE_RE.search(ln)
            if m_b:
                bid, bstep, summary = m_b.group(1).strip(), int(m_b.group(2)), m_b.group(3).strip()
                prev_b = beats_by_id.get(bid)
                if prev_b is None or summary != prev_b.summary:
                    if prev_b is not None and superseded_beat_summaries is not None and prev_b.summary.strip():
                        superseded_beat_summaries.add(prev_b.summary.strip())
                    beats_by_id[bid] = BeatRecord(step_index=bstep, beat_id=bid, summary=summary)
                continue

        m_fact = _FACT_LINE_RE.match(ln)
        if m_fact:
            scope, key, text = m_fact.group(1).strip(), m_fact.group(2).strip(), m_fact.group(3).strip()
            if key.lower() in retracted:
                facts_by_key.pop(key, None)
                continue
            if not _is_noise_line(text, min_len=1):
                prev = facts_by_key.get(key)
                # P0-3: Last-write-wins with actual effective step_index (NEVER prefer stale longer version!)
                if prev is None:
                    facts_by_key[key] = MemoryFactRecord(step_index=step_index, scope=scope, key=key, text=text)
                elif text != prev.text:
                    facts_by_key[key] = MemoryFactRecord(step_index=step_index, scope=scope, key=key, text=text)
            continue

        if section in ("leads", "rules") and ln.startswith("- ") and not _is_noise_line(ln[2:]):
            lkey = f"{section}:{_normalize_text(ln[2:])[:40]}"
            if lkey not in leads_by_key:
                leads_by_key[lkey] = MemoryFactRecord(
                    step_index=step_index,
                    scope=section,
                    key=lkey,
                    text=ln[2:].strip(),
                )


def _ingest_structured_memory_object(
    obj: dict[str, Any],
    *,
    default_step: int,
    dialogue_lines: list[DialogueRecord],
    seen_dialog_norms: set[str],
    facts_by_key: dict[str, MemoryFactRecord],
    entities_by_id: dict[str, EntityRecord],
    beats_by_id: dict[str, BeatRecord],
    leads_by_key: dict[str, MemoryFactRecord],
    retracted_keys_norm: set[str] | None = None,
    superseded_beat_summaries: set[str] | None = None,
) -> None:
    """Ingest optional explicit JSON snapshots with strict last-write-wins & retraction enforcement (`P0-3`)."""
    retracted = retracted_keys_norm if retracted_keys_norm is not None else set()
    for rk_field in ("retractedMemoryKeys", "retractMemoryKeys", "retractedKeys"):
        rk_list = obj.get(rk_field)
        if isinstance(rk_list, list):
            for rk in rk_list:
                ks = str(rk or "").strip().lower()
                if ks:
                    retracted.add(ks)

    # 1. Narrative archive lines
    for arch_key in ("narrativeArchive", "dialogueArchive", "archiveLines"):
        arch = obj.get(arch_key)
        if isinstance(arch, dict):
            arch = arch.get("lines") or arch.get("entries") or []
        if isinstance(arch, list):
            for entry in arch:
                if isinstance(entry, str):
                    txt, stp, reg = entry.strip(), default_step, "archive"
                elif isinstance(entry, dict):
                    txt = str(entry.get("text") or entry.get("line") or "").strip()
                    stp = int(entry.get("stepIndex") or entry.get("step") or default_step)
                    reg = str(entry.get("speaker") or entry.get("region") or "archive")
                    if entry.get("speaker") and ":" not in txt and "：" not in txt:
                        txt = f"{entry['speaker']}：{txt}"
                else:
                    continue
                norm = _normalize_text(txt)
                if txt and not _is_noise_line(txt) and norm and norm not in seen_dialog_norms:
                    seen_dialog_norms.add(norm)
                    dialogue_lines.append(DialogueRecord(step_index=stp, region=reg, text=txt))

    # 2. Entities table (strict last-write-wins + retraction!)
    for ent_key in ("entityTableSnapshot", "entities", "curatedEntities"):
        ents = obj.get(ent_key)
        if isinstance(ents, dict):
            iter_ents = [{"id": k, **(v if isinstance(v, dict) else {"summary": str(v)})} for k, v in ents.items()]
        elif isinstance(ents, list):
            iter_ents = [e for e in ents if isinstance(e, dict)]
        else:
            iter_ents = []
        for e in iter_ents:
            eid = str(e.get("entityId") or e.get("id") or e.get("name") or "").strip()
            if not eid:
                continue
            if eid.lower() in retracted or bool(e.get("retracted")) or bool(e.get("deleted")):
                retracted.add(eid.lower())
                entities_by_id.pop(eid, None)
                continue
            kind = str(e.get("kind") or e.get("type") or "entity").strip().lower()
            raw_attr_sources: list[dict[str, Any]] = []
            if isinstance(e.get("attributes"), dict):
                # Preserve top-level identity/alias fields (`name`, `displayName`, `aliases`, `names`, etc.)
                # alongside nested `attributes` so array aliases are NEVER dropped on ingest (`P0-4`)!
                raw_attr_sources.append(
                    {
                        k: v
                        for k, v in e.items()
                        if k not in ("attributes", "entityId", "id", "kind", "type", "stepIndex", "updatedStep", "lastSeenStep", "firstSeenStep", "retracted", "deleted")
                    }
                )
                raw_attr_sources.append(e["attributes"])
            else:
                raw_attr_sources.append(e)
            attrs: dict[str, str] = {}
            for src_map in raw_attr_sources:
                for k, v in src_map.items():
                    if k in ("entityId", "id", "kind", "type", "stepIndex", "updatedStep", "lastSeenStep", "firstSeenStep", "retracted", "deleted"):
                        continue
                    if isinstance(v, (str, int, float)) and not isinstance(v, bool):
                        attrs[str(k)] = str(v)
                    elif isinstance(v, (list, tuple, set)):
                        vals = [
                            str(item).strip()
                            for item in (sorted(v, key=str) if isinstance(v, set) else v)
                            if isinstance(item, (str, int, float)) and not isinstance(item, bool) and str(item).strip()
                        ]
                        if vals:
                            attrs[str(k)] = ", ".join(dict.fromkeys(vals))
            stp = int(e.get("updatedStep") or e.get("lastSeenStep") or e.get("stepIndex") or e.get("firstSeenStep") or default_step)
            prev_e = entities_by_id.get(eid)
            if prev_e is None or stp >= prev_e.step_index:
                merged_attrs = dict(prev_e.attributes) if prev_e is not None else {}
                merged_attrs.update(attrs)
                entities_by_id[eid] = EntityRecord(
                    step_index=stp,
                    entity_id=eid,
                    kind=kind or (prev_e.kind if prev_e else "entity"),
                    attributes=merged_attrs,
                    raw_text=json.dumps(merged_attrs, ensure_ascii=False, sort_keys=True),
                )

    # 3. Episodic beats / timeline (strict last-write-wins + global retraction registration!)
    for beat_key in ("timelineMemorySnapshot", "episodicBeats", "beats", "chapterEvents"):
        beats = obj.get(beat_key)
        if isinstance(beats, dict):
            beats = beats.get("beats") or beats.get("events") or []
        if isinstance(beats, list):
            for idx, b in enumerate(beats):
                if not isinstance(b, dict):
                    continue
                bid = str(b.get("beatId") or b.get("id") or f"beat-snap-{idx+1}")
                summary = str(b.get("summary") or b.get("text") or b.get("description") or "").strip()
                if bid.lower() in retracted or bool(b.get("retracted")) or bool(b.get("deleted")):
                    # P0-3: Register retracted beat ID AND its old summary into global `retracted` so `final_wm` purges it too!
                    retracted.add(bid.lower())
                    old_b = beats_by_id.pop(bid, None)
                    for old_txt in (summary, old_b.summary if old_b is not None else ""):
                        clean_old = str(old_txt or "").strip().lower()
                        if len(clean_old) >= 6:
                            retracted.add(clean_old)
                    continue
                stp = int(b.get("updatedStep") or b.get("stepIndex") or b.get("step") or default_step)
                prev_b = beats_by_id.get(bid)
                if summary and (prev_b is None or stp >= prev_b.step_index):
                    if prev_b is not None and prev_b.summary.strip() and prev_b.summary.strip() != summary and superseded_beat_summaries is not None:
                        superseded_beat_summaries.add(prev_b.summary.strip())
                    beats_by_id[bid] = BeatRecord(step_index=stp, beat_id=bid, summary=summary)

    # 4. Lead ledger / memory facts (strict last-write-wins + retraction!)
    for led_key in ("leadLedgerSnapshot", "leads", "memoryLedgerSnapshot"):
        led = obj.get(led_key)
        if isinstance(led, dict):
            facts = led.get("facts")
            if isinstance(facts, dict):
                for fk, fv in facts.items():
                    fk_s = str(fk).strip()
                    if not fk_s:
                        continue
                    if fk_s.lower() in retracted or (isinstance(fv, dict) and (fv.get("retracted") or fv.get("deleted"))):
                        retracted.add(fk_s.lower())
                        facts_by_key.pop(fk_s, None)
                        continue
                    if isinstance(fv, dict):
                        txt = str(fv.get("fact") or fv.get("text") or "").strip()
                        stp = int(fv.get("updatedStep") or fv.get("stepIndex") or default_step)
                        sc = str(fv.get("scope") or "general")
                        prev_f = facts_by_key.get(fk_s)
                        if txt and not _is_noise_line(txt, min_len=1) and (prev_f is None or stp >= prev_f.step_index):
                            facts_by_key[fk_s] = MemoryFactRecord(step_index=stp, scope=sc, key=fk_s, text=txt)
                    elif isinstance(fv, str) and fv.strip():
                        txt = fv.strip()
                        prev_f = facts_by_key.get(fk_s)
                        if not _is_noise_line(txt, min_len=1) and (prev_f is None or default_step >= prev_f.step_index):
                            facts_by_key[fk_s] = MemoryFactRecord(step_index=default_step, scope="general", key=fk_s, text=txt)
            items = led.get("leads") or led.get("entries") or []
        elif isinstance(led, list):
            items = led
        else:
            items = []
        for idx, it in enumerate(items):
            if not isinstance(it, dict):
                continue
            lid = str(it.get("leadId") or it.get("id") or f"lead-{idx+1}")
            txt = str(it.get("summary") or it.get("fact") or it.get("text") or it.get("description") or "").strip()
            if lid.lower() in retracted or bool(it.get("retracted")) or bool(it.get("deleted")):
                retracted.add(lid.lower())
                old_l = leads_by_key.pop(lid, None)
                for old_txt in (txt, old_l.text if old_l is not None else ""):
                    clean_old = str(old_txt or "").strip().lower()
                    if len(clean_old) >= 6:
                        retracted.add(clean_old)
                continue
            stp = int(it.get("updatedStep") or it.get("stepIndex") or default_step)
            prev_l = leads_by_key.get(lid)
            if txt and not _is_noise_line(txt, min_len=1) and (prev_l is None or stp >= prev_l.step_index):
                leads_by_key[lid] = MemoryFactRecord(step_index=stp, scope="leads", key=lid, text=txt)


def _select_active_worldline_turns_with_caps(
    raw_turns: Sequence[dict[str, Any]],
    *,
    default_session: str,
    target_session_id: str | None = None,
) -> tuple[list[dict[str, Any]], str, int | None, dict[int, int]]:
    """Select ONLY the final active `(sessionId, timelineEpoch)` worldline branch (`P0-3`).

    Also returns `ancestor_step_caps` mapping each retained ancestor `timelineEpoch` to its exact
    multi-hop cumulative minimum `effective_step_cap` so standalone retraction events can NEVER
    use a relaxed direct-ancestor restore step.
    """
    if not raw_turns:
        return [], default_session, None, {}
    segments = _partition_turns_by_session_epoch(raw_turns, default_session=default_session)
    if not segments:
        return list(raw_turns), default_session, None, {}

    if target_session_id:
        matching = [s for s in segments if str(s.get("session_id") or "") == target_session_id]
        if not matching:
            return [], target_session_id, None, {}
        segments = matching

    # Scope strictly to the primary/final session (never mix multiple sessions into one QA corpus)
    final_sid = str(segments[-1].get("session_id") or default_session)
    session_segs = [s for s in segments if str(s.get("session_id") or default_session) == final_sid]
    active_seg = session_segs[-1]
    active_turns: list[dict[str, Any]] = list(active_seg["turns"])
    active_epoch = active_seg["timeline_epoch"] if type(active_seg["timeline_epoch"]) is int else None
    ancestor_step_caps: dict[int, int] = {}

    if len(session_segs) > 1 and active_turns:
        # P0-3: Walk the FULL multi-hop ancestor chain (`Epoch 0 -> 1 -> 2 -> ...`) backwards via `restoredFromStep`
        # & `parentTimelineEpoch`/`parentEpoch` with `visited` cycle guard and monotonic cumulative min `effective_step_cap`.
        # If an explicit `parentTimelineEpoch`/`parentEpoch` is missing, stop immediately (NEVER jump to an unrelated branch!).
        chain_slices: list[list[dict[str, Any]]] = [list(active_turns)]
        cur_seg_idx = len(session_segs) - 1
        visited_seg_indices: set[int] = {cur_seg_idx}
        effective_step_cap: int | None = None

        while cur_seg_idx > 0:
            cur_turns = session_segs[cur_seg_idx].get("turns") or []
            if not cur_turns:
                break
            first_t = cur_turns[0]
            mr0 = first_t.get("metaReflection") if isinstance(first_t.get("metaReflection"), dict) else {}
            restored_step = first_t.get("restoredFromStep") or mr0.get("restoredFromStep")
            if not (isinstance(restored_step, int) and not isinstance(restored_step, bool) and restored_step > 0):
                break
            effective_step_cap = restored_step if effective_step_cap is None else min(effective_step_cap, restored_step)

            parent_epoch = first_t.get("parentTimelineEpoch")
            if parent_epoch is None:
                parent_epoch = first_t.get("parentEpoch")
            if parent_epoch is None:
                parent_epoch = mr0.get("parentTimelineEpoch")
            if parent_epoch is None:
                parent_epoch = mr0.get("parentEpoch")

            parent_idx: int | None = None
            if isinstance(parent_epoch, int) and not isinstance(parent_epoch, bool):
                for j in range(cur_seg_idx - 1, -1, -1):
                    if session_segs[j].get("timeline_epoch") == parent_epoch:
                        parent_idx = j
                        break
            else:
                # P0-3: Missing explicit `parentTimelineEpoch`/`parentEpoch` MUST NEVER blindly inherit
                # an abandoned prior branch `cur_seg_idx - 1`!
                parent_idx = None

            if parent_idx is None or parent_idx in visited_seg_indices:
                break
            visited_seg_indices.add(parent_idx)
            if type(parent_epoch) is int:
                ancestor_step_caps[parent_epoch] = (
                    min(ancestor_step_caps[parent_epoch], effective_step_cap)
                    if parent_epoch in ancestor_step_caps
                    else effective_step_cap
                )
            parent_turns = [
                t for t in (session_segs[parent_idx].get("turns") or [])
                if int(t.get("stepIndex") or 0) <= effective_step_cap
            ]
            if parent_turns:
                chain_slices.append(parent_turns)
            cur_seg_idx = parent_idx

        active_turns = [t for sl in reversed(chain_slices) for t in sl]

    return active_turns, final_sid, active_epoch, ancestor_step_caps


def _select_active_worldline_turns(
    raw_turns: Sequence[dict[str, Any]],
    *,
    default_session: str,
    target_session_id: str | None = None,
) -> tuple[list[dict[str, Any]], str, int | None]:
    active_turns, final_sid, active_epoch, _ = _select_active_worldline_turns_with_caps(
        raw_turns,
        default_session=default_session,
        target_session_id=target_session_id,
    )
    return active_turns, final_sid, active_epoch


def load_run_narrative_corpus(
    run_dir: Path | str,
    *,
    short_term_tail_steps: int = 10,
    scenario_id: str | None = None,
    session_id: str | None = None,
) -> NarrativeCorpus:
    """Read-only loader enforcing single-scenario, single-session, active-worldline (`timelineEpoch`) isolation (`P0-3`, `P1-4`)."""
    root = Path(run_dir)
    if not root.exists():
        raise FileNotFoundError(f"Run directory does not exist: {root}")

    # Select ONE deterministic scenario directory (never merge unrelated scenarios into one QA corpus!)
    raw_candidates: list[Path] = []
    if (root / "sft_raw_turns.jsonl").is_file():
        raw_candidates.append(root / "sft_raw_turns.jsonl")
    else:
        raw_candidates.extend(sorted(root.glob("*/sft_raw_turns.jsonl")))

    step_candidates: list[Path] = []
    if (root / "steps.jsonl").is_file():
        step_candidates.append(root / "steps.jsonl")
    else:
        step_candidates.extend(sorted(root.glob("*/steps.jsonl")))

    selected_raw: Path | None = None
    selected_steps: Path | None = None
    if raw_candidates:
        if scenario_id:
            for p in raw_candidates:
                if p.parent.name == scenario_id:
                    selected_raw = p
                    break
        if selected_raw is None:
            # Deterministically pick the longest scenario file (tie-broken by path string)
            selected_raw = max(
                raw_candidates,
                key=lambda p: (sum(1 for ln in p.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()), p.as_posix()),
            )
        sc_dir = selected_raw.parent
    elif step_candidates:
        if scenario_id:
            for p in step_candidates:
                if p.parent.name == scenario_id:
                    selected_steps = p
                    break
        if selected_steps is None:
            selected_steps = max(
                step_candidates,
                key=lambda p: (sum(1 for ln in p.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()), p.as_posix()),
            )
        sc_dir = selected_steps.parent
    else:
        sc_dir = root

    chosen_sc_id = sc_dir.name
    dialogue_lines: list[DialogueRecord] = []
    seen_dialog_norms: set[str] = set()
    facts_by_key: dict[str, MemoryFactRecord] = {}
    entities_by_id: dict[str, EntityRecord] = {}
    beats_by_id: dict[str, BeatRecord] = {}
    leads_by_key: dict[str, MemoryFactRecord] = {}
    retracted_keys_norm: set[str] = set()
    superseded_beat_summaries: set[str] = set()
    game_id = "unknown"
    max_step = 0
    final_wm = ""
    active_sid = session_id or f"{root.name}:{chosen_sc_id}"
    active_epoch: int | None = None
    has_multiple_worldlines = False
    per_turn_visible: list[tuple[int, str]] = []

    if selected_raw is not None:
        raw_turns: list[dict[str, Any]] = []
        for ln in selected_raw.read_text(encoding="utf-8", errors="replace").splitlines():
            if not ln.strip():
                continue
            try:
                raw_turns.append(json.loads(ln))
            except ValueError:
                continue

        # Track whether multiple sessions or timelineEpochs existed in the trace
        seen_wls = {
            (
                str(t.get("sessionId") or "").strip(),
                t.get("timelineEpoch") if t.get("timelineEpoch") is not None else (t.get("metaReflection") or {}).get("timelineEpoch"),
            )
            for t in raw_turns
            if isinstance(t, dict)
        }
        has_multiple_worldlines = len(seen_wls) > 1

        # P0-3: Strict single-session active worldline selection (`timelineEpoch` isolation!)
        active_turns, active_sid, active_epoch, ancestor_step_caps = _select_active_worldline_turns_with_caps(
            raw_turns,
            default_session=f"{root.name}:{chosen_sc_id}",
            target_session_id=session_id,
        )

        # Load active-worldline epoch-matched retracted memory keys from standalone meta-recovery-events.jsonl (`P0-3`),
        # strictly enforcing the multi-hop cumulative minimum `ancestor_step_caps[ev_ep]` computed during worldline
        # selection so abandoned future events on rolled-back ancestor epochs NEVER apply!
        ev_idx = _load_meta_recovery_events(root, sc_dir)
        active_epochs_set: set[int] = set()
        for t in active_turns:
            if not isinstance(t, dict):
                continue
            mr_t = t.get("metaReflection") if isinstance(t.get("metaReflection"), dict) else {}
            ep_t = t.get("timelineEpoch") if type(t.get("timelineEpoch")) is int else mr_t.get("timelineEpoch")
            if type(ep_t) is int:
                active_epochs_set.add(ep_t)
        if active_epoch is not None:
            active_epochs_set.add(active_epoch)
        for ev_obj in (ev_idx.get("events") or ()):
            if not isinstance(ev_obj, dict):
                continue
            ev_sid = str(ev_obj.get("sessionId") or "").strip()
            ev_ep = ev_obj.get("timelineEpoch")
            if ev_sid != active_sid or (active_epochs_set and ev_ep not in active_epochs_set):
                continue
            if type(ev_ep) is int and active_epoch is not None and ev_ep != active_epoch:
                ep_cap = ancestor_step_caps.get(ev_ep, 0)
                ev_step = (
                    ev_obj.get("appliedStepIndex")
                    or ev_obj.get("stepIndex")
                    or ev_obj.get("triggerStepIndex")
                    or ev_obj.get("evaluatedStepIndex")
                )
                if not (isinstance(ev_step, int) and not isinstance(ev_step, bool) and ev_step <= ep_cap):
                    continue
            retracted_keys_norm |= _get_mr_retracted_keys({}, ev_obj)

        for idx, turn in enumerate(active_turns):
            step_idx = int(turn.get("stepIndex") or (idx + 1))
            max_step = max(max_step, step_idx)
            if game_id == "unknown" and turn.get("gameId"):
                game_id = str(turn["gameId"]).strip()

            mr = turn.get("metaReflection") if isinstance(turn.get("metaReflection"), dict) else {}
            turn_retract = _get_mr_retracted_keys(mr, None)
            if turn_retract:
                retracted_keys_norm |= turn_retract
                for rk in list(facts_by_key.keys()):
                    if rk.lower() in retracted_keys_norm:
                        facts_by_key.pop(rk, None)
                for lk in list(leads_by_key.keys()):
                    if lk.lower() in retracted_keys_norm or any(
                        _text_mentions_retracted(leads_by_key[lk].text, rt) for rt in retracted_keys_norm
                    ):
                        leads_by_key.pop(lk, None)

            obs_b = turn.get("observationBefore") if isinstance(turn.get("observationBefore"), dict) else {}
            scene_key = str(obs_b.get("surfaceHash") or "")
            turn_vis_texts: list[str] = []
            for blk in (obs_b.get("visibleTextBlocks") or []):
                if not isinstance(blk, dict):
                    continue
                txt = str(blk.get("text") or "").strip()
                reg = str(blk.get("region") or "text").strip()
                if not txt or _is_noise_line(txt):
                    continue
                turn_vis_texts.append(txt)
                norm = _normalize_text(txt)
                if norm and norm not in seen_dialog_norms:
                    seen_dialog_norms.add(norm)
                    dialogue_lines.append(DialogueRecord(step_index=step_idx, region=reg, text=txt, scene_key=scene_key))
            # P1-4: Record EVERY chronological turn's visible screen text (even if empty!) so Arm B strictly
            # sees ONLY the last `short_term_tail_steps` chronological turns, never cherry-picking old non-empty turns!
            per_turn_visible.append((step_idx, " | ".join(turn_vis_texts[:4])))

            wm = str(turn.get("workingMemoryDigest") or "").strip()
            if wm and wm != "Memory ledger is currently empty.":
                final_wm = strip_meta_recovery_directives(wm, retract_keys=retracted_keys_norm)
                _parse_working_memory_snapshot(
                    wm_text=wm,
                    step_index=step_idx,
                    facts_by_key=facts_by_key,
                    entities_by_id=entities_by_id,
                    beats_by_id=beats_by_id,
                    leads_by_key=leads_by_key,
                    retracted_keys_norm=retracted_keys_norm,
                    superseded_beat_summaries=superseded_beat_summaries,
                )

            for note in (turn.get("memoryNotesWritten") or []):
                if not isinstance(note, dict):
                    continue
                nk = str(note.get("key") or "").strip()
                nf = str(note.get("fact") or "").strip()
                ns = str(note.get("scope") or "general").strip()
                if not nk or nk.lower() in retracted_keys_norm:
                    continue
                if nf and not _is_noise_line(nf, min_len=1):
                    prev = facts_by_key.get(nk)
                    # P0-3: Last-write-wins with effective step_index
                    if prev is None or nf != prev.text:
                        facts_by_key[nk] = MemoryFactRecord(
                            step_index=step_idx,
                            scope=ns,
                            key=nk,
                            text=nf,
                        )

            _ingest_structured_memory_object(
                turn,
                default_step=step_idx,
                dialogue_lines=dialogue_lines,
                seen_dialog_norms=seen_dialog_norms,
                facts_by_key=facts_by_key,
                entities_by_id=entities_by_id,
                beats_by_id=beats_by_id,
                leads_by_key=leads_by_key,
                retracted_keys_norm=retracted_keys_norm,
                superseded_beat_summaries=superseded_beat_summaries,
            )

    elif selected_steps is not None:
        # Supplement from steps.jsonl when sft_raw_turns.jsonl is absent — with strict active-worldline isolation (`P0-3`)
        # AND NEVER backfilling Arm B from thought/rationale (`P1-4`)!
        raw_step_rows: list[dict[str, Any]] = []
        for ln in selected_steps.read_text(encoding="utf-8", errors="replace").splitlines():
            if not ln.strip():
                continue
            try:
                raw_step_rows.append(json.loads(ln))
            except ValueError:
                continue
        seen_step_wls = {
            (
                str(t.get("sessionId") or "").strip(),
                t.get("timelineEpoch") if t.get("timelineEpoch") is not None else (t.get("metaReflection") or {}).get("timelineEpoch"),
            )
            for t in raw_step_rows
            if isinstance(t, dict)
        }
        has_multiple_worldlines = len(seen_step_wls) > 1
        active_steps, active_sid, active_epoch, step_ancestor_caps = _select_active_worldline_turns_with_caps(
            raw_step_rows,
            default_session=f"{root.name}:{chosen_sc_id}",
            target_session_id=session_id,
        )
        # Also detect un-epoched stepIndex rollbacks inside `steps.jsonl` (e.g. step 1..15 then reset to step 1..6 -> keep latest branch)
        if active_steps and active_epoch is None:
            pruned_steps: list[dict[str, Any]] = []
            last_s = -1
            for st_r in active_steps:
                cur_s = int(st_r.get("stepIndex") or 0)
                if cur_s > 0 and last_s > 0 and cur_s <= last_s:
                    pruned_steps = [x for x in pruned_steps if int(x.get("stepIndex") or 0) < cur_s]
                pruned_steps.append(st_r)
                if cur_s > 0:
                    last_s = cur_s
            active_steps = pruned_steps

        # P0-3: Load active-worldline epoch-matched retracted memory keys from standalone meta-recovery-events.jsonl on `steps.jsonl` fallback too,
        # strictly enforcing the multi-hop cumulative minimum `step_ancestor_caps[ev_ep]`!
        ev_idx_steps = _load_meta_recovery_events(root, sc_dir)
        active_step_epochs: set[int] = set()
        for t in active_steps:
            if not isinstance(t, dict):
                continue
            mr_t = t.get("metaReflection") if isinstance(t.get("metaReflection"), dict) else {}
            ep_t = t.get("timelineEpoch") if type(t.get("timelineEpoch")) is int else mr_t.get("timelineEpoch")
            if type(ep_t) is int:
                active_step_epochs.add(ep_t)
        if active_epoch is not None:
            active_step_epochs.add(active_epoch)
        for ev_obj in (ev_idx_steps.get("events") or ()):
            if not isinstance(ev_obj, dict):
                continue
            ev_sid = str(ev_obj.get("sessionId") or "").strip()
            ev_ep = ev_obj.get("timelineEpoch")
            if ev_sid != active_sid or (active_step_epochs and ev_ep not in active_step_epochs):
                continue
            if type(ev_ep) is int and active_epoch is not None and ev_ep != active_epoch:
                ep_cap = step_ancestor_caps.get(ev_ep, 0)
                ev_step = (
                    ev_obj.get("appliedStepIndex")
                    or ev_obj.get("stepIndex")
                    or ev_obj.get("triggerStepIndex")
                    or ev_obj.get("evaluatedStepIndex")
                )
                if not (isinstance(ev_step, int) and not isinstance(ev_step, bool) and ev_step <= ep_cap):
                    continue
            retracted_keys_norm |= _get_mr_retracted_keys({}, ev_obj)

        for idx, st_row in enumerate(active_steps):
            step_idx = int(st_row.get("stepIndex") or (idx + 1))
            max_step = max(max_step, step_idx)
            mr_st = st_row.get("metaReflection") if isinstance(st_row.get("metaReflection"), dict) else {}
            retracted_keys_norm |= _get_mr_retracted_keys(mr_st, None)
            wm_st = str(st_row.get("workingMemoryDigest") or "").strip()
            if wm_st and wm_st != "Memory ledger is currently empty.":
                final_wm = wm_st
                _parse_working_memory_snapshot(
                    wm_text=wm_st,
                    step_index=step_idx,
                    facts_by_key=facts_by_key,
                    entities_by_id=entities_by_id,
                    beats_by_id=beats_by_id,
                    leads_by_key=leads_by_key,
                    retracted_keys_norm=retracted_keys_norm,
                    superseded_beat_summaries=superseded_beat_summaries,
                )
            vis_list: list[str] = []
            for blk in (st_row.get("visibleTextBlocks") or (st_row.get("observationBefore") or {}).get("visibleTextBlocks") or []):
                if isinstance(blk, dict):
                    t_vis = str(blk.get("text") or "").strip()
                    if t_vis and not _is_noise_line(t_vis):
                        vis_list.append(t_vis)
            per_turn_visible.append((step_idx, " | ".join(vis_list[:4])))
            for t_vis in vis_list:
                norm = _normalize_text(t_vis)
                if norm and norm not in seen_dialog_norms:
                    seen_dialog_norms.add(norm)
                    dialogue_lines.append(DialogueRecord(step_index=step_idx, region="screen", text=t_vis))
            _ingest_structured_memory_object(
                st_row,
                default_step=step_idx,
                dialogue_lines=dialogue_lines,
                seen_dialog_norms=seen_dialog_norms,
                facts_by_key=facts_by_key,
                entities_by_id=entities_by_id,
                beats_by_id=beats_by_id,
                leads_by_key=leads_by_key,
                retracted_keys_norm=retracted_keys_norm,
                superseded_beat_summaries=superseded_beat_summaries,
            )

    # Optional standalone memory snapshot JSONs strictly within the selected scenario directory AND worldline-verified (`P0-3`)!
    snap_names = ("memory-snapshot.json", "narrative-archive.json", "persistent-memory.json", "memory_snapshot.json")
    snap_dirs = [sc_dir] if sc_dir != root else [root]
    for sdir in snap_dirs:
        for sname in snap_names:
            sp = sdir / sname
            if not sp.is_file():
                continue
            try:
                snap_obj = json.loads(sp.read_text(encoding="utf-8", errors="replace"))
            except ValueError:
                continue
            if not isinstance(snap_obj, dict):
                continue
            snap_sid = str(snap_obj.get("sessionId") or snap_obj.get("session_id") or "").strip()
            snap_ep_raw = snap_obj.get("timelineEpoch") if snap_obj.get("timelineEpoch") is not None else snap_obj.get("epoch")
            snap_ep: int | None = None
            if snap_ep_raw is not None:
                try:
                    snap_ep = int(snap_ep_raw)
                except (TypeError, ValueError):
                    continue
            # Reject mismatched sessionId or timelineEpoch; also reject untagged snapshots when multiple worldlines or rolled-back epoch > 0 exist!
            if active_sid:
                if snap_sid and snap_sid != active_sid:
                    continue
                if not snap_sid and (has_multiple_worldlines or (active_epoch is not None and active_epoch > 0)):
                    continue
            if active_epoch is not None:
                if snap_ep is not None and snap_ep != active_epoch:
                    continue
                if snap_ep is None and (has_multiple_worldlines or active_epoch > 0):
                    continue
            _ingest_structured_memory_object(
                snap_obj,
                default_step=max(1, max_step),
                dialogue_lines=dialogue_lines,
                seen_dialog_norms=seen_dialog_norms,
                facts_by_key=facts_by_key,
                entities_by_id=entities_by_id,
                beats_by_id=beats_by_id,
                leads_by_key=leads_by_key,
                retracted_keys_norm=retracted_keys_norm,
                superseded_beat_summaries=superseded_beat_summaries,
            )

    # Final retraction & LWW consistency purge across ALL 5 tables including `beats_by_id` AND `final_wm` (`P0-3`)!
    if retracted_keys_norm:
        for rk in list(facts_by_key.keys()):
            if rk.lower() in retracted_keys_norm:
                facts_by_key.pop(rk, None)
        for eid in list(entities_by_id.keys()):
            if eid.lower() in retracted_keys_norm:
                entities_by_id.pop(eid, None)
        for lk in list(leads_by_key.keys()):
            if lk.lower() in retracted_keys_norm or any(
                _text_mentions_retracted(leads_by_key[lk].text, rt) for rt in retracted_keys_norm
            ):
                leads_by_key.pop(lk, None)
        for bid in list(beats_by_id.keys()):
            if bid.lower() in retracted_keys_norm or any(
                _text_mentions_retracted(beats_by_id[bid].summary, rt) for rt in retracted_keys_norm
            ):
                beats_by_id.pop(bid, None)

    # Re-sanitize `final_wm` AFTER all turns & structured snapshots finish accumulating `retracted_keys_norm` and LWW fact updates!
    if final_wm:
        final_wm = strip_meta_recovery_directives(final_wm, retract_keys=retracted_keys_norm)
        if final_wm == "(empty)":
            final_wm = ""
        else:
            # Drop ANY line referencing a retracted key or retracted/superseded beat/lead summary (strict identifier boundary!)
            # AND rewrite overwritten LWW fact & beat lines so Arm A NEVER sees stale beat summaries (`P0-3`)!
            active_beat_summaries_low = {b.summary.strip().lower() for b in beats_by_id.values() if b.summary.strip()}
            stale_beat_summaries_low = {
                s.strip().lower()
                for s in superseded_beat_summaries
                if len(s.strip()) >= 4 and s.strip().lower() not in active_beat_summaries_low
            }
            rebuilt_wm_lines: list[str] = []
            for wm_ln in final_wm.splitlines():
                if retracted_keys_norm and any(_text_mentions_retracted(wm_ln, rk) for rk in retracted_keys_norm):
                    continue
                wm_strip = wm_ln.strip()
                wm_low = wm_strip.lower()
                # Inline `[Entities]: eid[kind]{k=v, ...}; ...` -> rewrite each entity to latest LWW attributes or drop if retracted (`P0-3`)!
                if wm_low.startswith("[entities]:") or (wm_low.startswith("[entities]") and "]" in wm_strip and wm_strip.split("]", 1)[1].strip()):
                    hdr_e, rest_e = wm_strip.split("]", 1)
                    body_e = rest_e.lstrip(": ").strip()
                    new_ents: list[str] = []
                    for part_e in body_e.split(";"):
                        part_s = part_e.strip()
                        if not part_s:
                            continue
                        m_ent = _ENTITY_LINE_RE.search(part_s)
                        if m_ent:
                            eid_s = m_ent.group(1).strip()
                            if eid_s.lower() in retracted_keys_norm:
                                continue
                            cur_e = entities_by_id.get(eid_s)
                            if cur_e is not None:
                                attr_str = ", ".join(f"{ak}={av}" for ak, av in sorted(cur_e.attributes.items()))
                                new_ents.append(f"{cur_e.entity_id}[{cur_e.kind}]{{{attr_str}}}")
                                continue
                        new_ents.append(part_s)
                    if new_ents:
                        rebuilt_wm_lines.append(f"{hdr_e}]: " + "; ".join(new_ents))
                    continue
                # Standalone entity line matching `eid[kind]{...}` -> rewrite to latest LWW attributes!
                m_ent_ln = _ENTITY_LINE_RE.search(wm_strip)
                if m_ent_ln and not wm_low.startswith("[episodic beats]"):
                    eid_l = m_ent_ln.group(1).strip()
                    if eid_l.lower() in retracted_keys_norm:
                        continue
                    cur_e = entities_by_id.get(eid_l)
                    if cur_e is not None:
                        attr_str = ", ".join(f"{ak}={av}" for ak, av in sorted(cur_e.attributes.items()))
                        prefix_e = "- " if wm_strip.startswith("- ") else ""
                        rebuilt_wm_lines.append(f"{prefix_e}{cur_e.entity_id}[{cur_e.kind}]{{{attr_str}}}")
                        continue
                # Inline `[Episodic Beats]: beat-1(s2): old | beat-2(s5): cur` -> rewrite each segment to latest LWW summary!
                if wm_low.startswith("[episodic beats]:") or (wm_low.startswith("[episodic beats]") and "]" in wm_strip and wm_strip.split("]", 1)[1].strip()):
                    hdr, rest = wm_strip.split("]", 1)
                    body = rest.lstrip(": ").strip()
                    new_segs: list[str] = []
                    for seg in re.split(r"\s*\|\s*|(?=\bbeat-[A-Za-z0-9_.-]+\s*\(s\d+\):)", body):
                        seg_s = seg.strip()
                        if not seg_s:
                            continue
                        m_seg = _BEAT_LINE_RE.search(seg_s)
                        if m_seg:
                            bid_s = m_seg.group(1).strip()
                            if bid_s.lower() in retracted_keys_norm:
                                continue
                            cur_b = beats_by_id.get(bid_s)
                            if cur_b is not None:
                                new_segs.append(f"{cur_b.beat_id}(s{cur_b.step_index}): {cur_b.summary}")
                                continue
                        if stale_beat_summaries_low and any(_text_mentions_retracted(seg_s, st_b) for st_b in stale_beat_summaries_low):
                            continue
                        new_segs.append(seg_s)
                    if new_segs:
                        rebuilt_wm_lines.append(f"{hdr}]: " + " | ".join(new_segs))
                    continue
                # Multiline `- beat-1 (s2): old` -> rewrite to latest LWW summary or drop if retracted!
                m_b_ln = _BEAT_LINE_RE.search(wm_strip)
                if m_b_ln:
                    bid_l = m_b_ln.group(1).strip()
                    if bid_l.lower() in retracted_keys_norm:
                        continue
                    cur_b = beats_by_id.get(bid_l)
                    if cur_b is not None:
                        if cur_b.summary != m_b_ln.group(3).strip():
                            prefix_b = "- " if wm_strip.startswith("- ") else ""
                            rebuilt_wm_lines.append(f"{prefix_b}{cur_b.beat_id} (s{cur_b.step_index}): {cur_b.summary}")
                            continue
                # Drop any remaining line carrying a superseded old beat summary
                if stale_beat_summaries_low and any(_text_mentions_retracted(wm_ln, st_b) for st_b in stale_beat_summaries_low):
                    continue
                m_f = _FACT_LINE_RE.match(wm_strip)
                if m_f:
                    fk = m_f.group(2).strip()
                    ft = m_f.group(3).strip()
                    if fk.lower() in retracted_keys_norm:
                        continue
                    cur_f = facts_by_key.get(fk)
                    if cur_f is not None and cur_f.text != ft:
                        rebuilt_wm_lines.append(f"- ({cur_f.scope}) {cur_f.key}: {cur_f.text}")
                        continue
                rebuilt_wm_lines.append(wm_ln)
            final_wm = "\n".join(rebuilt_wm_lines).strip()

    facts_list = sorted(facts_by_key.values(), key=lambda x: (x.step_index, x.key, x.text))
    entities_list = sorted(entities_by_id.values(), key=lambda x: (x.step_index, x.entity_id, x.raw_text))
    beats_list = sorted(beats_by_id.values(), key=lambda x: (x.step_index, x.beat_id, x.summary))
    leads_list = sorted(leads_by_key.values(), key=lambda x: (x.step_index, x.key, x.text))
    dialogue_lines.sort(key=lambda x: (x.step_index, x.region, x.text))

    if max_step == 0:
        all_steps = [
            *(d.step_index for d in dialogue_lines),
            *(f.step_index for f in facts_list),
            *(b.step_index for b in beats_list),
        ]
        max_step = max(all_steps) if all_steps else 1

    # P1-4: Strict fair Arm B baseline = ONLY visible screen text from the last `short_term_tail_steps` turns!
    # NEVER backfills from historical `narrativeArchive`, `dialogue_lines`, or model `thought`/`rationale`!
    tail_n = max(1, int(short_term_tail_steps))
    recent_turns_slice = per_turn_visible[-tail_n:]
    recent_dialog_window = [tx for _, tx in recent_turns_slice if tx]
    short_term_text = "\n".join(recent_dialog_window)

    sample_texts = [*(f.text for f in facts_list[:40]), *(d.text for d in dialogue_lines[:40]), *(b.summary for b in beats_list[:20])]
    lang = _detect_corpus_language(sample_texts)

    return NarrativeCorpus(
        run_dir=str(root),
        game_id=game_id,
        total_steps=max_step,
        language=lang,
        dialogue_lines=dialogue_lines,
        memory_facts=facts_list,
        entities=entities_list,
        beats=beats_list,
        leads_and_rules=leads_list,
        final_memory_digest=final_wm,
        short_term_window_text=short_term_text,
        scenario_id=chosen_sc_id,
        session_id=active_sid,
        active_timeline_epoch=active_epoch,
        retracted_memory_keys=sorted(retracted_keys_norm),
    )


def _time_bucket(step_index: int, total_steps: int) -> str:
    if total_steps <= 3:
        return "early"
    ratio = float(step_index) / float(max(1, total_steps))
    if ratio <= 1.0 / 3.0:
        return "early"
    if ratio <= 2.0 / 3.0:
        return "mid"
    return "late"


def _is_valid_speaker_name(name: str) -> bool:
    s = name.strip()
    if not s or len(s) < 2 or len(s) > 16:
        return False
    if s.lower() in _GENERIC_SPEAKER_STOPWORDS:
        return False
    if re.search(r"[0-9？?！!。，,：:【】\[\]()（）]", s):
        return False
    if _NON_SPEAKER_FRAG_RE.search(s):
        return False
    return True


def _build_speaker_candidates(corpus: NarrativeCorpus) -> list[NarrativeQAQuestion]:
    out: list[NarrativeQAQuestion] = []
    seen_quotes: set[str] = set()
    lang = corpus.language

    known_chars: set[str] = set()
    char_alias_groups: dict[str, set[str]] = {}
    _char_id_keys = (
        "name",
        "displayname",
        "display_name",
        "canonicalname",
        "canonical_name",
        "fullname",
        "full_name",
        "shortname",
        "short_name",
        "title",
        "label",
    )
    _char_alias_keys = ("alias", "aliases", "names", "alternativenames", "alternative_names", "aka")
    for ent in corpus.entities:
        group_names: list[str] = []
        attrs_ci = {k.lower(): v for k, v in ent.attributes.items() if isinstance(v, str) and v.strip()}
        for k in _char_id_keys:
            v = attrs_ci.get(k, "").strip()
            if v:
                group_names.append(v)
        for ak, raw_a in ent.attributes.items():
            if ak.lower() not in _char_alias_keys:
                continue
            if isinstance(raw_a, str) and raw_a.strip():
                for part in re.split(r"[,，;/|]+", raw_a):
                    if part.strip():
                        group_names.append(part.strip())
            elif isinstance(raw_a, (list, tuple, set)):
                for item in raw_a:
                    if isinstance(item, str) and item.strip():
                        group_names.append(item.strip())
        if _is_valid_speaker_name(ent.entity_id):
            group_names.append(ent.entity_id.strip())
        uniq_group = list(dict.fromkeys(g for g in group_names if g))
        if ent.kind in ("character", "person", "npc", "witness", "suspect", "protagonist", "client"):
            for g in uniq_group:
                if _is_valid_speaker_name(g):
                    known_chars.add(g)
        if len(uniq_group) >= 1:
            for g in uniq_group:
                ng = _normalize_text(g)
                if ng:
                    char_alias_groups.setdefault(ng, set()).update(uniq_group)

    sources: list[tuple[str, int, str, str]] = []
    for f in corpus.memory_facts:
        sources.append(("memory_fact", f.step_index, f.text, f.key))
    for b in corpus.beats:
        sources.append(("episodic_beat", b.step_index, b.summary, b.beat_id))
    for d in corpus.dialogue_lines:
        if "dialog" in d.region.lower() or "archive" in d.region.lower() or "：" in d.text or ":" in d.text:
            sources.append(("dialogue", d.step_index, d.text, d.region))

    for src_type, step_idx, raw_txt, ref_key in sources:
        txt = re.sub(r"\s+", " ", raw_txt).strip()
        if _BATTLE_HUD_LINE_RE.search(txt):
            continue
        speaker = ""
        utterance = ""

        m_verb = _SPEAKER_VERB_RE.search(txt)
        if m_verb:
            cand_spk = m_verb.group(1).strip()
            cand_utt = m_verb.group(2).strip().strip("「」『』\"'“”")
            if _is_valid_speaker_name(cand_spk) and len(cand_utt) >= 8:
                speaker, utterance = cand_spk, cand_utt

        if not speaker:
            m_col = _SPEAKER_COLON_RE.match(txt)
            if m_col:
                cand_spk = m_col.group(1).strip()
                cand_utt = m_col.group(2).strip().strip("「」『』\"'“”")
                if _is_valid_speaker_name(cand_spk) and len(cand_utt) >= 8:
                    if not any(k in cand_spk.lower() for k in _ITEM_KEY_CUES):
                        speaker, utterance = cand_spk, cand_utt

        if not speaker and src_type == "dialogue":
            m_lead = _DIALOG_LEADING_SPEAKER_RE.match(txt)
            if m_lead:
                cand_spk = m_lead.group(1).strip()
                cand_utt = m_lead.group(2).strip()
                if (
                    _is_valid_speaker_name(cand_spk)
                    and (not known_chars or cand_spk in known_chars)
                    and len(cand_utt) >= 12
                    and not re.match(r"^\d", cand_utt)
                    and not _BATTLE_HUD_LINE_RE.search(cand_utt)
                ):
                    speaker, utterance = cand_spk, cand_utt

        if not speaker or not utterance:
            continue
        # P0-4: Global normalized masking of ALL speaker occurrences & known character aliases in snippet!
        linked_aliases = sorted(char_alias_groups.get(_normalize_text(speaker), set()))
        speaker_aliases = list(dict.fromkeys([speaker, *linked_aliases]))
        snippet = _mask_all_answer_occurrences(
            utterance[:72].strip(),
            speaker_aliases,
            "【某角色】" if lang == "zh" else "[someone]",
        )
        q_norm = _normalize_text(snippet)[:36]
        if not q_norm or q_norm in seen_quotes:
            continue
        seen_quotes.add(q_norm)

        q_text = (
            f"在剧情记录中，是谁说出、提出或做出了如下关键表述：「{snippet}」？请直接回答角色姓名或身份。"
            if lang == "zh"
            else f'In the story log, who stated or proposed the following: "{snippet}"? Answer with the speaker name.'
        )
        out.append(
            NarrativeQAQuestion(
                question_id="",
                category="speaker_attribution",
                time_span_bucket=_time_bucket(step_idx, corpus.total_steps),
                source_step=step_idx,
                question=q_text,
                expected_answers=speaker_aliases,
                required_numeric_tokens=[],
                evidence_anchor={
                    "source_type": src_type,
                    "step_index": step_idx,
                    "record_ref": ref_key,
                    "quote": txt[:240],
                },
                language=lang,
            )
        )
    return out


def _build_item_evidence_candidates(corpus: NarrativeCorpus) -> list[NarrativeQAQuestion]:
    out: list[NarrativeQAQuestion] = []
    seen_items: set[str] = set()
    lang = corpus.language
    ph_item = "【该物品/证物】" if lang == "zh" else "[this item]"

    _entity_identity_keys = frozenset(
        {
            "name",
            "names",
            "title",
            "displayname",
            "display_name",
            "canonicalname",
            "canonical_name",
            "itemname",
            "item_name",
            "fullname",
            "full_name",
            "shortname",
            "short_name",
            "alias",
            "aliases",
            "alternativenames",
            "alternative_names",
            "aka",
            "label",
            "id",
            "entityid",
            "entity_id",
        }
    )

    # Pre-index entity alias groups across `corpus.entities` so BOTH fact-based AND entity-based item QA
    # mask ALL linked aliases (`P0-4`: e.g. `星月徽章` <-> `夜之眼`) and never emit duplicate alias questions!
    item_alias_groups: dict[str, set[str]] = {}
    for ent in corpus.entities:
        attrs_ci_e = {k.lower(): v for k, v in ent.attributes.items() if isinstance(v, str) and v.strip()}
        grp_vals: list[str] = [ent.entity_id]
        for ik in (
            "name",
            "displayname",
            "display_name",
            "canonicalname",
            "canonical_name",
            "itemname",
            "item_name",
            "fullname",
            "full_name",
            "shortname",
            "short_name",
            "title",
            "label",
        ):
            if attrs_ci_e.get(ik):
                grp_vals.append(attrs_ci_e[ik])
        for ak, raw_a in ent.attributes.items():
            if ak.lower() not in ("alias", "aliases", "names", "alternativenames", "alternative_names", "aka"):
                continue
            if isinstance(raw_a, str) and raw_a.strip():
                for part in re.split(r"[,，;/|]+", raw_a):
                    if part.strip():
                        grp_vals.append(part.strip())
            elif isinstance(raw_a, (list, tuple, set)):
                for item in raw_a:
                    if isinstance(item, str) and item.strip():
                        grp_vals.append(item.strip())
        uniq_grp = list(dict.fromkeys(v.strip() for v in grp_vals if v and v.strip()))
        for v in uniq_grp:
            nv = _normalize_text(v)
            if nv:
                item_alias_groups.setdefault(nv, set()).update(uniq_grp)

    # 1) Memory facts describing items/evidence
    for f in corpus.memory_facts:
        txt = re.sub(r"\s+", " ", f.text).strip()
        item_name = ""
        item_desc = ""

        m_pref = _ITEM_TEXT_PREFIX_RE.match(txt)
        if m_pref:
            item_name = m_pref.group(1).strip(" 「」『』\"'“”()（）")
            item_desc = m_pref.group(2).strip()
        elif any(cue in f.key.lower() for cue in _ITEM_KEY_CUES):
            parts = re.split(r"——|：|(?<!\d):(?!\d)", txt, maxsplit=1)
            if len(parts) == 2 and 2 <= len(parts[0].strip()) <= 28 and len(parts[1].strip()) >= 10:
                item_name = re.sub(r"^(?:证物|物证|道具|物品|线索|Evidence|Item|Clue)\s*\d*\s*[（(]?", "", parts[0].strip(), flags=re.I).strip(" ）)：:")
                item_name = re.sub(r"[（(][^）)]*$", "", item_name).strip()
                item_desc = parts[1].strip()

        if not item_name or not item_desc or len(item_name) < 2 or item_name.lower() in _ENTITY_STOPWORDS:
            continue
        item_norm = _normalize_text(item_name)
        if not item_norm:
            continue
        linked_item_aliases = sorted(item_alias_groups.get(item_norm, set()))
        item_aliases = list(dict.fromkeys([item_name, *linked_item_aliases]))
        alias_norms = {_normalize_text(a) for a in item_aliases if _normalize_text(a)}
        if not alias_norms or (alias_norms & seen_items):
            continue
        seen_items.update(alias_norms)

        # P0-4: Global masking of item_name AND all linked entity aliases in description!
        masked_desc = _mask_all_answer_occurrences(item_desc[:96], item_aliases, ph_item)
        q_text = (
            f"在已获取或检视的道具/证物记录中，对应以下特征或场景描述的是哪一件物品/证物：「{masked_desc}」？请写出准确名称。"
            if lang == "zh"
            else f'Which acquired item or piece of evidence matches this description/scene: "{masked_desc}"? Give its exact name.'
        )
        out.append(
            NarrativeQAQuestion(
                question_id="",
                category="item_evidence_property",
                time_span_bucket=_time_bucket(f.step_index, corpus.total_steps),
                source_step=f.step_index,
                question=q_text,
                expected_answers=item_aliases,
                required_numeric_tokens=[],
                evidence_anchor={
                    "source_type": "memory_fact",
                    "step_index": f.step_index,
                    "record_ref": f.key,
                    "quote": txt[:240],
                },
                language=lang,
            )
        )

    # 2) Structured Entity table items (`P0-4`: exclude & mask ALL identity keys `entity_id`, `displayName`, `name`, `canonicalName`, `aliases`!)
    for ent in corpus.entities:
        if ent.kind not in ("item", "evidence", "object", "clue", "artifact", "document", "key"):
            continue
        attrs_ci = {k.lower(): v for k, v in ent.attributes.items() if isinstance(v, str) and v.strip()}
        display_name = (
            attrs_ci.get("name")
            or attrs_ci.get("displayname")
            or attrs_ci.get("display_name")
            or attrs_ci.get("canonicalname")
            or attrs_ci.get("canonical_name")
            or attrs_ci.get("itemname")
            or attrs_ci.get("item_name")
            or attrs_ci.get("fullname")
            or attrs_ci.get("full_name")
            or attrs_ci.get("title")
            or attrs_ci.get("label")
            or ent.entity_id
        )
        raw_alias_vals: list[str] = [display_name, ent.entity_id]
        for ik in (
            "name",
            "displayname",
            "display_name",
            "canonicalname",
            "canonical_name",
            "itemname",
            "item_name",
            "fullname",
            "full_name",
            "shortname",
            "short_name",
            "title",
            "label",
        ):
            if attrs_ci.get(ik):
                raw_alias_vals.append(attrs_ci[ik])
        for ak, raw_a in ent.attributes.items():
            if ak.lower() not in ("alias", "aliases", "names", "alternativenames", "alternative_names", "aka"):
                continue
            if isinstance(raw_a, str) and raw_a.strip():
                for part in re.split(r"[,，;/|]+", raw_a):
                    if part.strip():
                        raw_alias_vals.append(part.strip())
            elif isinstance(raw_a, (list, tuple, set)):
                for item in raw_a:
                    if isinstance(item, str) and item.strip():
                        raw_alias_vals.append(item.strip())
        aliases = list(dict.fromkeys(v.strip() for v in raw_alias_vals if v and v.strip()))
        prop_parts = [
            f"{k}={_mask_all_answer_occurrences(v, aliases, ph_item)}"
            for k, v in sorted(ent.attributes.items())
            if k.lower() not in _entity_identity_keys and v
        ]
        if not prop_parts:
            continue
        item_norm = _normalize_text(display_name)
        if not item_norm or item_norm in seen_items:
            continue
        seen_items.add(item_norm)
        desc = "; ".join(prop_parts[:3])[:110]
        q_text = (
            f"实体表中记录了具备以下属性的关键物品/证物（{desc}），它的名称或标识是什么？"
            if lang == "zh"
            else f"Which recorded item/evidence in the entity table has these properties ({desc})?"
        )
        expected = list(dict.fromkeys(aliases))
        out.append(
            NarrativeQAQuestion(
                question_id="",
                category="item_evidence_property",
                time_span_bucket=_time_bucket(ent.step_index, corpus.total_steps),
                source_step=ent.step_index,
                question=q_text,
                expected_answers=expected,
                required_numeric_tokens=[],
                evidence_anchor={
                    "source_type": "entity",
                    "step_index": ent.step_index,
                    "record_ref": ent.entity_id,
                    "quote": ent.raw_text[:240],
                },
                language=lang,
            )
        )
    return out


def _build_numeric_temporal_place_candidates(corpus: NarrativeCorpus) -> list[NarrativeQAQuestion]:
    out: list[NarrativeQAQuestion] = []
    seen_sigs: set[str] = set()
    lang = corpus.language
    ph_blank = "【____】" if lang == "zh" else "[____]"

    sources: list[tuple[str, int, str, str]] = [
        *(("memory_fact", f.step_index, f.text, f.key) for f in corpus.memory_facts),
        *(("episodic_beat", b.step_index, b.summary, b.beat_id) for b in corpus.beats),
        *(("dialogue", d.step_index, d.text, d.region) for d in corpus.dialogue_lines),
    ]

    for src_type, step_idx, raw_txt, ref_key in sources:
        txt = re.sub(r"\s+", " ", raw_txt).strip()
        if len(txt) < 14:
            continue

        # 1) Numeric / temporal / code detail (`P0-4`: mask ALL occurrences across local_ctx!)
        m_num = _NUMERIC_DETAIL_RE.search(txt)
        if m_num:
            ans = m_num.group(0).strip()
            if ans != str(step_idx) and (":" in ans or "-" in ans or "月" in ans or len(ans) >= 2):
                start = max(0, m_num.start() - 36)
                end = min(len(txt), m_num.end() + 36)
                local_ctx = txt[start:end].strip()
                req_nums = sorted(_extract_numeric_signature_tokens(ans))
                masked = _mask_all_answer_occurrences(local_ctx, [ans, *req_nums], ph_blank)
                sig = f"num:{_normalize_text(ans)}:{_normalize_text(masked)[:24]}"
                if sig not in seen_sigs:
                    seen_sigs.add(sig)
                    q_text = (
                        f"根据剧情与线索记录，请补全以下关键时间/数字/编号细节中【____】处的准确内容：「{masked}」"
                        if lang == "zh"
                        else f'Fill in the exact missing number, timestamp, or code for [____] from the story record: "{masked}"'
                    )
                    out.append(
                        NarrativeQAQuestion(
                            question_id="",
                            category="numeric_temporal_place_detail",
                            time_span_bucket=_time_bucket(step_idx, corpus.total_steps),
                            source_step=step_idx,
                            question=q_text,
                            expected_answers=[ans],
                            required_numeric_tokens=req_nums,
                            evidence_anchor={
                                "source_type": src_type,
                                "step_index": step_idx,
                                "record_ref": ref_key,
                                "quote": txt[:240],
                            },
                            language=lang,
                        )
                    )
                    continue

        # 2) Explicit place / location detail (`P0-4`: mask ALL occurrences across local_ctx!)
        m_pl = _PLACE_CLAUSE_RE.search(txt)
        if m_pl:
            raw_place = m_pl.group(1) or m_pl.group(2) or ""
            place = raw_place.strip(" ：:，。\"'“”「」")
            if 2 <= len(place) <= 16 and place.lower() not in _ENTITY_STOPWORDS:
                start = max(0, m_pl.start() - 28)
                end = min(len(txt), m_pl.end() + 28)
                local_ctx = txt[start:end].strip()
                masked = _mask_all_answer_occurrences(local_ctx, [place], ph_blank)
                sig = f"place:{_normalize_text(place)}"
                if sig not in seen_sigs:
                    seen_sigs.add(sig)
                    q_text = (
                        f"根据剧情与线索记录，以下描述中【____】所指的具体地点名称是什么：「{masked}」？"
                        if lang == "zh"
                        else f'What exact place or location belongs in [____] based on the story record: "{masked}"?'
                    )
                    out.append(
                        NarrativeQAQuestion(
                            question_id="",
                            category="numeric_temporal_place_detail",
                            time_span_bucket=_time_bucket(step_idx, corpus.total_steps),
                            source_step=step_idx,
                            question=q_text,
                            expected_answers=[place],
                            required_numeric_tokens=sorted(_extract_numeric_signature_tokens(place)),
                            evidence_anchor={
                                "source_type": src_type,
                                "step_index": step_idx,
                                "record_ref": ref_key,
                                "quote": txt[:240],
                            },
                            language=lang,
                        )
                    )
    return out


def _collect_known_anchor_terms(corpus: NarrativeCorpus) -> list[str]:
    terms: set[str] = set()
    for ent in corpus.entities:
        for k in ("name", "displayName", "title"):
            v = ent.attributes.get(k, "").strip()
            if 2 <= len(v) <= 16 and v.lower() not in _ENTITY_STOPWORDS and not re.search(r"\d", v):
                terms.add(v)
    for f in corpus.memory_facts:
        m_sp = _SPEAKER_VERB_RE.search(f.text)
        if m_sp and _is_valid_speaker_name(m_sp.group(1)):
            terms.add(m_sp.group(1).strip())
        m_it = _ITEM_TEXT_PREFIX_RE.match(f.text)
        if m_it:
            nm = m_it.group(1).strip(" 「」『』\"'“”()（）")
            if 2 <= len(nm) <= 16 and nm.lower() not in _ENTITY_STOPWORDS and not re.search(r"\d", nm):
                terms.add(nm)
        m_prof = re.match(r"^(?:人证|角色|证人|嫌疑人|人物|Character|Witness|Suspect)\s*[-—：:]\s*([\u4e00-\u9fffA-Za-z·]{2,12})", f.text, re.I)
        if m_prof and _is_valid_speaker_name(m_prof.group(1)):
            terms.add(m_prof.group(1).strip())
    # P2-3: Deterministic tie-breaking across processes (`PYTHONHASHSEED`-invariant!)
    return sorted(terms, key=lambda t: (-len(t), _normalize_text(t), t))


def _extract_anchor_subject_tokens(text: str, known_terms: Sequence[str] = ()) -> set[str]:
    out: set[str] = set()
    raw = str(text or "")
    for term in known_terms:
        if term in raw:
            out.add(term)
    for seg in re.split(r"[\s，。！？；：、（）()《》「」『』“”\"'—\-·/|,:;!?]+|[的了在是与和但而并以被将把对从于为及有就还很也都这那个]", raw):
        s = seg.strip()
        if not s or len(s) < 2 or re.search(r"\d", s):
            continue
        low = s.lower()
        if low in _ENTITY_STOPWORDS or low in _GENERIC_SPEAKER_STOPWORDS:
            continue
        if any(ui_tok in s for ui_tok in ("点击", "查看", "详情", "按钮", "界面", "菜单", "截图", "时间", "步骤", "回合", "新人")):
            continue
        if s.startswith("者") or s.endswith("里"):
            continue
        if not s.isascii() and 2 <= len(s) <= 6:
            out.add(s)
    for tok in re.findall(r"[A-Z][a-z]{2,14}(?:\s+[A-Z][a-z]{2,14})?", raw):
        if tok.lower() not in _ENTITY_STOPWORDS and tok.lower() not in _GENERIC_SPEAKER_STOPWORDS:
            out.add(tok)
    return out


def _build_cross_turn_contradiction_or_causality_candidates(corpus: NarrativeCorpus) -> list[NarrativeQAQuestion]:
    out: list[NarrativeQAQuestion] = []
    seen_pairs: set[tuple[str, str]] = set()
    lang = corpus.language
    known_terms = _collect_known_anchor_terms(corpus)

    timeline_records: list[tuple[str, int, str, str]] = [
        *(("memory_fact", f.step_index, f.text, f.key) for f in corpus.memory_facts),
        *(("episodic_beat", b.step_index, b.summary, b.beat_id) for b in corpus.beats),
    ]
    if len(timeline_records) < 2:
        timeline_records.extend(("dialogue", d.step_index, d.text, d.region) for d in corpus.dialogue_lines[:120])
    # P2-3: Full deterministic sort key
    timeline_records.sort(key=lambda x: (x[1], x[0], x[3], _normalize_text(x[2]), x[2]))

    indexed_subjects = [
        (rec, _extract_anchor_subject_tokens(rec[2], known_terms=known_terms))
        for rec in timeline_records
        if len(rec[2].strip()) >= 14
    ]

    for i in range(len(indexed_subjects)):
        rec_a, sub_a = indexed_subjects[i]
        if not sub_a:
            continue
        for j in range(i + 1, len(indexed_subjects)):
            rec_b, sub_b = indexed_subjects[j]
            step_span = rec_b[1] - rec_a[1]
            if step_span < 2:
                continue
            shared_all = sub_a & sub_b
            if not shared_all:
                continue
            known_set = set(known_terms)
            # P2-3: Deterministic tie-breaking by `(_normalize_text(t), t)`
            shared = sorted(
                shared_all,
                key=lambda t: (0 if t in known_set else 1, -len(t), _normalize_text(t), t),
            )
            m_causal = _CONTRADICTION_OR_CAUSAL_RE.search(rec_b[2])
            has_causal_or_contra = m_causal is not None
            nums_b = _NUMERIC_DETAIL_RE.findall(rec_b[2])
            if not has_causal_or_contra and not nums_b:
                continue

            subj = shared[0]
            pair_key = (_normalize_text(subj), _normalize_text(rec_b[2])[:32])
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)

            # P0-4: Require concrete late causal/contradiction conclusion — NEVER accept a bare early/single number as full answer!
            tail_clause = rec_b[2][m_causal.start() :].strip(" ：:，,") if m_causal else rec_b[2]
            ans_core = tail_clause[:72].strip()
            early_nums = _extract_numeric_signature_tokens(_strip_step_metadata_tokens(rec_a[2]))
            late_nums = _extract_numeric_signature_tokens(_strip_step_metadata_tokens(ans_core))
            # Only newly introduced late numbers (not already printed in early prompt!) are required numeric tokens
            req_nums = sorted(late_nums - early_nums)
            expected_list = [ans_core]

            early_snip = rec_a[2][:68].strip()
            q_text = (
                f"早期剧情（步骤 {rec_a[1]}）曾记录关于「{subj}」的信息：「{early_snip}」。"
                f"在后续进展（步骤 {rec_b[1]}）中，围绕「{subj}」出现了什么新的因果事实、细节补充或前后矛盾？"
                if lang == "zh"
                else f'Earlier (step {rec_a[1]}), the log recorded about "{subj}": "{early_snip}". '
                f'Later (step {rec_b[1]}), what new causal development, detail, or contradiction emerged regarding "{subj}"?'
            )
            cand_q = NarrativeQAQuestion(
                question_id="",
                category="cross_turn_contradiction_or_causality",
                time_span_bucket=_time_bucket(rec_b[1], corpus.total_steps),
                source_step=rec_b[1],
                question=q_text,
                expected_answers=expected_list,
                required_numeric_tokens=req_nums,
                evidence_anchor={
                    "source_type": "cross_turn_pair",
                    "shared_subject": subj,
                    "step_span": step_span,
                    "anchor_early": {
                        "source_type": rec_a[0],
                        "step_index": rec_a[1],
                        "record_ref": rec_a[3],
                        "quote": rec_a[2][:200],
                    },
                    "anchor_late": {
                        "source_type": rec_b[0],
                        "step_index": rec_b[1],
                        "record_ref": rec_b[3],
                        "quote": rec_b[2][:200],
                    },
                },
                language=lang,
            )
            # P0-4: Copying the early stem alone MUST NEVER earn full credit (bypassing abstention markers like "不知道")!
            if score_qa_answer(cand_q, early_snip, ignore_abstention=True)["verdict"] == "correct":
                continue
            out.append(cand_q)
            break
    return out


def _question_leaks_answer(q: NarrativeQAQuestion) -> bool:
    """Hard post-generation stem leakage self-check (`P0-4`) across ALL categories including cross-turn!

    Bypasses the grader's abstention shortcut (`ignore_abstention=True`) so stems containing words like
    `"不知道"` or `"unknown"` can NEVER hide verbatim leaked answers!
    """
    stem = str(q.question or "")
    if not stem:
        return True
    # 1. Direct grader test with `ignore_abstention=True`: answering with the question stem itself must NEVER earn 'correct'!
    if score_qa_answer(q, stem, ignore_abstention=True)["verdict"] == "correct":
        return True
    stem_no_meta = _strip_step_metadata_tokens(stem)
    norm_stem = _normalize_text(stem_no_meta)
    stem_nums = _extract_numeric_signature_tokens(stem_no_meta)
    # 2. Verbatim normalized answer check across ALL categories & ALL answer types (including whitespace-variant numerics like `16 : 15`!)
    for exp in q.expected_answers:
        exp_nums = _extract_numeric_signature_tokens(exp)
        norm_exp = _normalize_text(exp)
        if exp_nums and _normalize_text("".join(sorted(exp_nums))) == norm_exp:
            if exp_nums <= stem_nums:
                return True
        # ALWAYS ALSO run normalized substring check (catches `16 : 15` / `16：15` for `16:15` without skipping!)
        if norm_exp and len(norm_exp) >= 2:
            if norm_exp.isdigit():
                if re.search(rf"(?<![0-9]){re.escape(norm_exp)}(?![0-9])", norm_stem):
                    return True
            elif norm_exp in norm_stem:
                return True
    return False


def _stratified_sample_questions(
    candidates: Sequence[NarrativeQAQuestion],
    *,
    limit: int,
    rng: random.Random,
) -> list[NarrativeQAQuestion]:
    if limit <= 0 or not candidates:
        return []
    by_bucket: dict[str, list[NarrativeQAQuestion]] = {"early": [], "mid": [], "late": []}
    for q in candidates:
        by_bucket.setdefault(q.time_span_bucket, []).append(q)
    # P2-3: Canonical pre-shuffle sort ensures 100% cross-process determinism under any `PYTHONHASHSEED`!
    for bname in ("early", "mid", "late"):
        pool = by_bucket.get(bname) or []
        pool.sort(key=lambda x: (x.source_step, _normalize_text(x.question), x.question))
        rng.shuffle(pool)

    picked: list[NarrativeQAQuestion] = []
    bucket_order = ["early", "mid", "late"]
    while len(picked) < limit:
        progressed = False
        for bname in bucket_order:
            pool = by_bucket.get(bname) or []
            if pool and len(picked) < limit:
                picked.append(pool.pop(0))
                progressed = True
        if not progressed:
            break
    picked.sort(key=lambda x: (x.source_step, _normalize_text(x.question), x.question))
    return picked


def generate_narrative_qa_suite(
    corpus: NarrativeCorpus,
    *,
    seed: int = 20261213,
    max_per_category: int = 5,
) -> dict[str, Any]:
    """Deterministically sample time-span-balanced, leak-free verifiable QA questions across all 4 memory categories."""
    rng = random.Random(int(seed))
    builders: list[tuple[str, Callable[[NarrativeCorpus], list[NarrativeQAQuestion]]]] = [
        ("speaker_attribution", _build_speaker_candidates),
        ("item_evidence_property", _build_item_evidence_candidates),
        ("numeric_temporal_place_detail", _build_numeric_temporal_place_candidates),
        ("cross_turn_contradiction_or_causality", _build_cross_turn_contradiction_or_causality_candidates),
    ]

    questions: list[NarrativeQAQuestion] = []
    candidate_pool_counts: dict[str, int] = {}
    dropped_stem_leakage: dict[str, int] = {}
    q_counter = 0

    for cat, fn in builders:
        raw_cands = fn(corpus)
        clean_cands: list[NarrativeQAQuestion] = []
        leaked_cnt = 0
        for cand in raw_cands:
            if _question_leaks_answer(cand):
                leaked_cnt += 1
                continue
            clean_cands.append(cand)
        candidate_pool_counts[cat] = len(clean_cands)
        dropped_stem_leakage[cat] = leaked_cnt
        selected = _stratified_sample_questions(clean_cands, limit=max_per_category, rng=rng)
        for q in selected:
            q_counter += 1
            q.question_id = f"q{q_counter:03d}_{cat[:4]}_s{q.source_step}"
            questions.append(q)

    return {
        "schemaVersion": "narrative_memory_qa_suite.v1",
        "run_dir": corpus.run_dir,
        "scenario_id": corpus.scenario_id,
        "session_id": corpus.session_id,
        "active_timeline_epoch": corpus.active_timeline_epoch,
        "game_id": corpus.game_id,
        "total_steps": corpus.total_steps,
        "language": corpus.language,
        "seed": int(seed),
        "corpus_stats": {
            "dialogue_lines": len(corpus.dialogue_lines),
            "memory_facts": len(corpus.memory_facts),
            "entities": len(corpus.entities),
            "episodic_beats": len(corpus.beats),
            "leads_and_rules": len(corpus.leads_and_rules),
            "retracted_memory_keys": len(corpus.retracted_memory_keys),
            "final_memory_digest_chars": len(corpus.final_memory_digest),
            "short_term_window_chars": len(corpus.short_term_window_text),
        },
        "candidate_pool_counts": candidate_pool_counts,
        "dropped_stem_leakage": dropped_stem_leakage,
        "selected_counts_by_category": dict(Counter(q.category for q in questions)),
        "selected_counts_by_time_span": dict(Counter(q.time_span_bucket for q in questions)),
        "questions": [q.to_dict() for q in questions],
    }


def _extract_ordered_structured_numeric_constraints(text: str) -> tuple[list[str], list[str]]:
    """Extract ordered numeric sequence AND unit-bound date/time/section tokens (`P1-5`).

    Prevents permuted dates/numbers (`12月3日` vs `3月12日`, `第5章第2节` vs `第2章第5节`) from matching via unordered sets!
    """
    nfkc = unicodedata.normalize("NFKC", str(text or "")).lower()
    # Unit-bound composite tokens (dates, times, chapter/section, room/floor)
    bound: list[str] = []
    for m in re.finditer(
        r"(\d{1,2})\s*月\s*(\d{1,2})\s*日"
        r"|(\d{1,2})\s*:\s*(\d{2})"
        r"|第\s*(\d+)\s*章\s*第\s*(\d+)\s*节"
        r"|(\d{1,4})\s*(年|月|日|号|时|点|分|秒|岁|栋|层|楼|章|节|室)",
        nfkc,
    ):
        if m.group(1) and m.group(2):
            bound.append(f"date:{int(m.group(1))}月{int(m.group(2))}日")
        elif m.group(3) and m.group(4):
            bound.append(f"time:{int(m.group(3))}:{m.group(4)}")
        elif m.group(5) and m.group(6):
            bound.append(f"chap:{int(m.group(5))}章{int(m.group(6))}节")
        elif m.group(7) and m.group(8):
            bound.append(f"unit:{m.group(7)}{m.group(8)}")
    # Ordered raw numeric sequence (preserving unary negative sign incl. `- 42` & decimals so `42.5kg` / `.42` != `42` and `- 42` != `42`!)
    nfkc_signed = nfkc.replace("\u2212", "-")
    num_seq = [
        re.sub(r"\s+", "", m.group(0))
        for m in re.finditer(rf"(?<![a-z0-9.])(?:-\s*)?\d+(?:\.\d+)?{_NUM_UNIT_RIGHT_BOUND}", nfkc_signed)
    ]
    return bound, num_seq


def _is_ordered_subsequence(needle: Sequence[str], haystack: Sequence[str]) -> bool:
    if not needle:
        return True
    it = iter(haystack)
    return all(any(h == n for h in it) for n in needle)


def _is_pure_numeric_or_code_answer(exp: str) -> bool:
    exp_nums = _extract_numeric_signature_tokens(exp)
    if not exp_nums:
        return False
    # True when expected answer is primarily numeric/timestamp/code/date (e.g. `42`, `-42`, `- 42`, `16:15`, `B-2`, `31岁`, `3月12日`)
    stripped = re.sub(
        r"(?:\d{1,2}\s*月\s*\d{1,2}\s*日|\d{1,2}:\d{2}|[A-Za-z]-\d+|-\s*\d+(?:\.\d+)?|\d+(?:\.\d+)?|\s|岁|小时|分钟|秒|栋|层|楼|张|次|天|年|月|日|号|分|点|米|第|章|节)",
        "",
        unicodedata.normalize("NFKC", exp).replace("\u2212", "-"),
    )
    return len(stripped) <= 1


def score_qa_answer(
    question: NarrativeQAQuestion | dict[str, Any],
    model_answer: str,
    *,
    ignore_abstention: bool = False,
) -> dict[str, Any]:
    """Deterministic anti-spoofing bilingual grader for narrative memory QA (`P1-5`: exact numeric boundary, ordering & negation)."""
    q = question.to_dict() if isinstance(question, NarrativeQAQuestion) else dict(question)
    raw_ans = str(model_answer or "").strip()
    low_ans = raw_ans.lower()
    expected_list = [str(x).strip() for x in (q.get("expected_answers") or []) if str(x).strip()]
    req_nums = [str(x).strip().lower() for x in (q.get("required_numeric_tokens") or []) if str(x).strip()]

    if not raw_ans or ((not ignore_abstention) and any(m in low_ans for m in _ABSTAIN_MARKERS)):
        return {
            "score": 0.0,
            "verdict": "incorrect",
            "matched_expected": None,
            "numeric_match_rate": 0.0 if req_nums else 1.0,
            "token_f1": 0.0,
            "abstained": True,
        }

    # P1-5: Strip step metadata (`step 42`, `[s42]`) AND pre/post negated entity clauses (`不是张三`, `not "Alice"`, `Alice was not...`)!
    clean_ans = _strip_negated_clauses(_strip_step_metadata_tokens(raw_ans))
    norm_ans = _normalize_text(clean_ans)
    ans_toks = _extract_eval_tokens(clean_ans)
    ans_nums = _extract_numeric_signature_tokens(clean_ans)
    ans_bound, ans_num_seq = _extract_ordered_structured_numeric_constraints(clean_ans)
    ans_bound_set = set(ans_bound)

    # P1-5: STRICT boundary exact token match for required numeric/timestamp tokens (NEVER substring `42` in `142`!)
    if req_nums:
        hit_nums = sum(1 for rn in req_nums if rn in ans_nums)
        num_rate = hit_nums / len(req_nums)
    else:
        num_rate = 1.0

    best_f1 = 0.0
    best_recall = 0.0
    matched_exact: str | None = None
    structured_order_mismatch = False
    for exp in expected_list:
        norm_exp = _normalize_text(exp)
        if not norm_exp:
            continue
        exp_bound, exp_num_seq = _extract_ordered_structured_numeric_constraints(exp)
        has_structured_constraint = bool(exp_bound) or len(exp_num_seq) >= 2
        if has_structured_constraint:
            bound_ok = all(b in ans_bound_set for b in exp_bound)
            seq_ok = _is_ordered_subsequence(exp_num_seq, ans_num_seq)
            if not (bound_ok and seq_ok):
                structured_order_mismatch = True
                continue

        if _is_pure_numeric_or_code_answer(exp):
            exp_nums = _extract_numeric_signature_tokens(exp)
            if exp_nums and exp_nums <= ans_nums:
                matched_exact = exp
                best_f1 = 1.0
                best_recall = 1.0
                break
            continue

        # For ASCII word answers, enforce non-alphanumeric boundaries; for CJK/mixed, match on negated-stripped text
        if exp.isascii() and len(exp) <= 18:
            exact_hit = re.search(rf"(?<![A-Za-z0-9]){re.escape(exp)}(?![A-Za-z0-9])", clean_ans, re.I) is not None
        else:
            exact_hit = bool(
                norm_exp in norm_ans
                or (len(norm_ans) >= 2 and norm_ans in norm_exp and len(norm_ans) / len(norm_exp) >= 0.7)
            )
        if exact_hit:
            matched_exact = exp
            best_f1 = 1.0
            best_recall = 1.0
            break

        exp_toks = _extract_eval_tokens(exp)
        if not exp_toks or not ans_toks:
            continue
        inter = len(exp_toks & ans_toks)
        if inter == 0:
            continue
        prec = inter / len(ans_toks)
        rec = inter / len(exp_toks)
        f1 = (2 * prec * rec) / (prec + rec)
        if f1 > best_f1:
            best_f1 = f1
        if rec > best_recall:
            best_recall = rec

    if structured_order_mismatch and matched_exact is None:
        return {
            "score": 0.0,
            "verdict": "incorrect",
            "matched_expected": None,
            "numeric_match_rate": 0.0,
            "token_f1": 0.0,
            "abstained": False,
        }

    category = str(q.get("category") or "")
    if matched_exact is not None and num_rate >= 1.0:
        score = 1.0
        verdict = "correct"
    elif req_nums and num_rate < 1.0:
        # Strict numeric accuracy gate: `142` or `step 42` for expected `42` gets 0.0!
        score = round(min(0.45, 0.5 * num_rate + (0.25 * best_recall if num_rate > 0 else 0.0)), 4)
        verdict = "partial" if score >= 0.25 else "incorrect"
    elif category == "cross_turn_contradiction_or_causality":
        combined = max(best_f1, best_recall * 0.9)
        if combined >= 0.55 and num_rate >= 1.0:
            score = round(min(1.0, max(0.8, combined)), 4)
            verdict = "correct"
        elif combined >= 0.28:
            score = round(combined, 4)
            verdict = "partial"
        else:
            score = round(combined, 4)
            verdict = "incorrect"
    else:
        combined = max(best_f1, best_recall * 0.85)
        if combined >= 0.75 and num_rate >= 1.0:
            score = round(min(1.0, combined), 4)
            verdict = "correct"
        elif combined >= 0.35:
            score = round(combined * 0.7, 4)
            verdict = "partial"
        else:
            score = round(combined * 0.4, 4)
            verdict = "incorrect"

    return {
        "score": float(score),
        "verdict": verdict,
        "matched_expected": matched_exact,
        "numeric_match_rate": round(float(num_rate), 4),
        "token_f1": round(float(best_f1), 4),
        "abstained": False,
    }


def _aggregate_scored_items(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    n = len(items)
    if n == 0:
        return {
            "total_questions": 0,
            "correct": 0,
            "partial": 0,
            "incorrect": 0,
            "strict_accuracy": 0.0,
            "mean_score": 0.0,
            "by_category": {},
            "by_time_span": {},
        }
    by_cat: dict[str, list[dict[str, Any]]] = {}
    by_span: dict[str, list[dict[str, Any]]] = {}
    for it in items:
        by_cat.setdefault(str(it["category"]), []).append(it)
        by_span.setdefault(str(it["time_span_bucket"]), []).append(it)

    def _mini(xs: Sequence[dict[str, Any]]) -> dict[str, Any]:
        c = sum(1 for x in xs if x["grade"]["verdict"] == "correct")
        p = sum(1 for x in xs if x["grade"]["verdict"] == "partial")
        m = sum(float(x["grade"]["score"]) for x in xs) / max(1, len(xs))
        return {
            "count": len(xs),
            "correct": c,
            "partial": p,
            "strict_accuracy": round(c / max(1, len(xs)), 4),
            "mean_score": round(m, 4),
        }

    correct = sum(1 for x in items if x["grade"]["verdict"] == "correct")
    partial = sum(1 for x in items if x["grade"]["verdict"] == "partial")
    incorrect = n - correct - partial
    mean_score = sum(float(x["grade"]["score"]) for x in items) / n
    return {
        "total_questions": n,
        "correct": correct,
        "partial": partial,
        "incorrect": incorrect,
        "strict_accuracy": round(correct / n, 4),
        "mean_score": round(mean_score, 4),
        "by_category": {k: _mini(v) for k, v in sorted(by_cat.items())},
        "by_time_span": {k: _mini(v) for k, v in sorted(by_span.items())},
    }


def evaluate_memory_retention_offline(
    suite: dict[str, Any],
    *,
    full_memory_text: str,
    short_term_text: str = "",
) -> dict[str, Any]:
    """Pure offline read-only diagnostic measuring ground-truth evidence retention in persisted memory vs short-term tail (`P1-5`).

    Strictly strips step/beat metadata (`[s42]`, `step 42`) and evaluates exact boundary numeric tokens &
    contextual anchor presence so step IDs or unrelated numbers can NEVER falsely satisfy retention.
    """
    questions = suite.get("questions") or []

    def _eval_blob(blob_text: str) -> dict[str, Any]:
        clean_blob = _strip_negated_clauses(_strip_step_metadata_tokens(blob_text))
        blob_norm = _normalize_text(clean_blob)
        blob_toks = _extract_eval_tokens(clean_blob)
        blob_nums = _extract_numeric_signature_tokens(clean_blob)
        blob_bound, blob_num_seq = _extract_ordered_structured_numeric_constraints(clean_blob)
        blob_bound_set = set(blob_bound)
        scored: list[dict[str, Any]] = []
        for q in questions:
            exps = [str(x) for x in (q.get("expected_answers") or []) if str(x).strip()]
            req_nums = [str(x).lower() for x in (q.get("required_numeric_tokens") or []) if str(x).strip()]
            num_ok = all(rn in blob_nums for rn in req_nums) if req_nums else True

            # Require contextual anchor linkage (evidence quote tokens present in blob, not just a stray number!)
            anc = q.get("evidence_anchor") or {}
            anchor_quote = str(
                anc.get("quote")
                or (anc.get("anchor_late") or {}).get("quote")
                or ""
            )
            anc_toks = _extract_eval_tokens(_strip_step_metadata_tokens(anchor_quote))
            anc_overlap = (len(anc_toks & blob_toks) / len(anc_toks)) if anc_toks else 1.0

            hit = False
            best_rec = 0.0
            structured_mismatch = False
            for exp in exps:
                ne = _normalize_text(exp)
                if not ne:
                    continue
                # P1-5: Enforce ordered multi-number & unit-bound date/time/chapter constraints in offline retention too!
                exp_bound, exp_num_seq = _extract_ordered_structured_numeric_constraints(exp)
                if bool(exp_bound) or len(exp_num_seq) >= 2:
                    if not (all(b in blob_bound_set for b in exp_bound) and _is_ordered_subsequence(exp_num_seq, blob_num_seq)):
                        structured_mismatch = True
                        continue
                if _is_pure_numeric_or_code_answer(exp):
                    exp_nums = _extract_numeric_signature_tokens(exp)
                    if exp_nums and exp_nums <= blob_nums and anc_overlap >= 0.30:
                        hit = True
                        best_rec = 1.0
                        break
                    continue
                if exp.isascii() and len(exp) <= 18:
                    if re.search(rf"(?<![A-Za-z0-9]){re.escape(exp)}(?![A-Za-z0-9])", clean_blob, re.I) and anc_overlap >= 0.25:
                        hit = True
                        best_rec = 1.0
                        break
                elif ne in blob_norm and anc_overlap >= 0.25:
                    hit = True
                    best_rec = 1.0
                    break
                et = _extract_eval_tokens(exp)
                if et:
                    rec = len(et & blob_toks) / len(et)
                    best_rec = max(best_rec, rec)
            if structured_mismatch and not hit:
                grade = {"score": 0.0, "verdict": "incorrect"}
            elif hit and num_ok:
                grade = {"score": 1.0, "verdict": "correct"}
            elif best_rec >= 0.65 and num_ok and anc_overlap >= 0.25:
                grade = {"score": round(best_rec, 4), "verdict": "correct"}
            elif best_rec >= 0.35 and anc_overlap >= 0.20:
                grade = {"score": round(best_rec * 0.6, 4), "verdict": "partial"}
            else:
                grade = {"score": 0.0, "verdict": "incorrect"}
            scored.append(
                {
                    "question_id": q["question_id"],
                    "category": q["category"],
                    "time_span_bucket": q["time_span_bucket"],
                    "source_step": q["source_step"],
                    "grade": grade,
                }
            )
        return _aggregate_scored_items(scored)

    full_summary = _eval_blob(full_memory_text)
    short_summary = _eval_blob(short_term_text)
    delta_acc = round(full_summary["strict_accuracy"] - short_summary["strict_accuracy"], 4)
    return {
        "schemaVersion": "narrative_memory_offline_retention.v1",
        "persisted_memory_retention": full_summary,
        "short_term_tail_retention": short_summary,
        "retention_accuracy_gain_over_short_term": delta_acc,
    }


def _default_openai_chat_transport(
    *,
    endpoint_url: str,
    model: str,
    messages: list[dict[str, str]],
    api_key: str = "EMPTY",
    timeout_s: float = 30.0,
    temperature: float = 0.0,
    max_tokens: int = 160,
) -> str:
    url = endpoint_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url = f"{url}/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
    }
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key or 'EMPTY'}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
        body = json.loads(resp.read().decode("utf-8", errors="replace"))
    choices = body.get("choices") or []
    if not choices:
        return ""
    msg = choices[0].get("message") or {}
    return str(msg.get("content") or "").strip()


def evaluate_openai_endpoint_on_qa_suite(
    *,
    suite: dict[str, Any],
    context_text: str,
    endpoint_url: str,
    model: str,
    api_key: str = "EMPTY",
    timeout_s: float = 30.0,
    max_context_chars: int = DEFAULT_MEMORY_CONTEXT_MAX_CHARS,
    transport_fn: Callable[..., str] | None = None,
) -> dict[str, Any]:
    """Evaluate a read-only OpenAI-compatible chat endpoint (e.g. `http://127.0.0.1:18080/v1`) on a generated QA suite.

    NOTE: Purely read-only; caller controls scheduling (do NOT call during live GPU contention).
    """
    call_fn = transport_fn or _default_openai_chat_transport
    questions = suite.get("questions") or []
    lang = str(suite.get("language") or "zh")
    ctx_clip = str(context_text or "")[: max(500, int(max_context_chars))]

    sys_msg = (
        "你是一个严格的剧情记忆评测受试者。请仅依据提供的记忆上下文简洁、准确地回答问题；若上下文未包含答案，请回答“不知道”。"
        if lang == "zh"
        else 'You are a strict narrative memory examinee. Answer concisely and accurately using ONLY the provided memory context; if missing, answer "unknown".'
    )

    per_question_results: list[dict[str, Any]] = []
    errors = 0
    for q in questions:
        usr_msg = (
            f"=== 记忆上下文 ===\n{ctx_clip}\n\n=== 考题 ===\n{q['question']}\n请用一句话直接给出核心答案："
            if lang == "zh"
            else f"=== Memory Context ===\n{ctx_clip}\n\n=== Question ===\n{q['question']}\nGive the direct factual answer concisely:"
        )
        try:
            ans = call_fn(
                endpoint_url=endpoint_url,
                model=model,
                messages=[
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": usr_msg},
                ],
                api_key=api_key,
                timeout_s=timeout_s,
            )
            err_msg = None
        except Exception as exc:  # noqa: BLE001
            ans = ""
            err_msg = str(exc)
            errors += 1

        grade = score_qa_answer(q, ans)
        per_question_results.append(
            {
                "question_id": q["question_id"],
                "category": q["category"],
                "time_span_bucket": q["time_span_bucket"],
                "source_step": q["source_step"],
                "question": q["question"],
                "expected_answers": q["expected_answers"],
                "model_answer": ans,
                "error": err_msg,
                "grade": grade,
                "evidence_anchor": q["evidence_anchor"],
            }
        )

    summary = _aggregate_scored_items(per_question_results)
    return {
        "schemaVersion": "narrative_memory_qa_endpoint_eval.v1",
        "endpoint_url": endpoint_url,
        "model": model,
        "request_errors": errors,
        "summary": summary,
        "results": per_question_results,
    }


def build_ab_evaluation_contexts(
    corpus: NarrativeCorpus,
    *,
    total_context_char_budget: int = DEFAULT_MEMORY_CONTEXT_MAX_CHARS,
    short_window_max_chars: int | None = None,
) -> dict[str, Any]:
    """Build strictly fair, symmetric A/B evaluation contexts (`P1-4`).

    Invariants:
    - Arm B (`arm_b_context`) and Arm A's recent-window prefix share the EXACT SAME window cap
      `eff_short_cap = min(budget, short_window_max_chars or max(400, budget // 2))` so Arm B NEVER
      receives a wider recent-window budget than Arm A, and Arm A ALWAYS strictly contains Arm B verbatim!
    - Both Arm A and Arm B respect `<= total_context_char_budget`, with exact per-layer character counts disclosed.
    """
    budget = max(500, int(total_context_char_budget))
    eff_short_cap = (
        min(budget, max(1, int(short_window_max_chars)))
        if short_window_max_chars is not None
        else min(budget, max(400, budget // 2))
    )

    raw_short = (corpus.short_term_window_text or "").strip()
    short_prefix_hdr = "[Recent Short-Term Window]\n"
    if raw_short:
        max_short_body = max(0, eff_short_cap - len(short_prefix_hdr))
        clipped_short_body = raw_short[:max_short_body]
        arm_b_context = f"{short_prefix_hdr}{clipped_short_body}"
    else:
        arm_b_context = ""

    mem_parts: list[str] = []
    if corpus.entities:
        ent_lines = [
            f"- {e.entity_id}[{e.kind}]{{{', '.join(f'{k}={v}' for k, v in sorted(e.attributes.items()))}}}"
            for e in corpus.entities
        ]
        mem_parts.append("[EntityTable]\n" + "\n".join(ent_lines))
    if corpus.leads_and_rules:
        lead_lines = [f"- ({x.scope}) {x.text}" for x in corpus.leads_and_rules]
        mem_parts.append("[LeadLedger & LearnedRules]\n" + "\n".join(lead_lines))
    if corpus.beats:
        beat_lines = [f"- {b.summary}" for b in corpus.beats]
        mem_parts.append("[EpisodicBeats]\n" + "\n".join(beat_lines))
    if corpus.memory_facts:
        fact_lines = [f"- ({f.scope}) {f.key}: {f.text}" for f in corpus.memory_facts]
        mem_parts.append("[TrackedMemoryFacts]\n" + "\n".join(fact_lines))
    if corpus.final_memory_digest:
        mem_parts.append("[FinalPersistedMemoryDigest]\n" + corpus.final_memory_digest)

    mem_joined = "\n\n".join(mem_parts)
    if arm_b_context:
        rem = max(0, budget - len(arm_b_context) - 2)
        persisted_slice = mem_joined[:rem] if rem > 0 and mem_joined else ""
        arm_a_context = f"{arm_b_context}\n\n{persisted_slice}".strip() if persisted_slice else arm_b_context
    else:
        persisted_slice = mem_joined[:budget]
        arm_a_context = persisted_slice

    return {
        "arm_a_context": arm_a_context,
        "arm_b_context": arm_b_context,
        "budget_audit": {
            "total_context_char_budget": budget,
            "short_window_cap_chars": eff_short_cap,
            "arm_a_total_chars": len(arm_a_context),
            "arm_a_recent_window_chars": len(arm_b_context),
            "arm_a_persisted_memory_chars": len(persisted_slice),
            "arm_b_total_chars": len(arm_b_context),
            "arm_a_strictly_contains_arm_b": (arm_b_context in arm_a_context) if arm_b_context else True,
        },
    }


def build_full_memory_context(
    corpus: NarrativeCorpus,
    *,
    max_chars: int = DEFAULT_MEMORY_CONTEXT_MAX_CHARS,
    short_window_max_chars: int | None = None,
) -> str:
    """Unified Arm A context builder (`P1-4`): ALWAYS includes exact Arm B short-term window + active-worldline persisted memory under one symmetric budget."""
    return build_ab_evaluation_contexts(
        corpus,
        total_context_char_budget=max_chars,
        short_window_max_chars=short_window_max_chars,
    )["arm_a_context"]


def _build_full_archive_context(corpus: NarrativeCorpus, max_chars: int = DEFAULT_MEMORY_CONTEXT_MAX_CHARS) -> str:
    return build_full_memory_context(corpus, max_chars=max_chars)


def _cli_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Read-only game-agnostic long-horizon narrative memory QA evaluator.")
    parser.add_argument("--run-dir", required=True, help="Path to any live run directory (read-only).")
    parser.add_argument("--out-json", required=True, help="Output path for QA suite & evaluation report JSON.")
    parser.add_argument("--seed", type=int, default=20261213, help="Deterministic sampling seed.")
    parser.add_argument("--max-per-category", type=int, default=5, help="Max questions sampled per QA category.")
    parser.add_argument("--short-term-tail-steps", type=int, default=10, help="Short-term baseline rolling tail window.")
    parser.add_argument("--max-context-chars", type=int, default=DEFAULT_MEMORY_CONTEXT_MAX_CHARS, help="Unified Arm A/B context budget.")
    parser.add_argument("--scenario-id", default=None, help="Optional scenario subdir name to evaluate.")
    parser.add_argument("--endpoint-url", default=None, help="Optional OpenAI-compatible base URL (e.g. http://127.0.0.1:18080/v1).")
    parser.add_argument("--model", default="local-model", help="Model alias for endpoint evaluation.")
    parser.add_argument("--api-key", default="EMPTY", help="API key for endpoint evaluation.")
    parser.add_argument("--timeout-s", type=float, default=30.0)
    args = parser.parse_args(list(argv) if argv is not None else None)

    corpus = load_run_narrative_corpus(
        args.run_dir,
        short_term_tail_steps=args.short_term_tail_steps,
        scenario_id=args.scenario_id,
    )
    suite = generate_narrative_qa_suite(corpus, seed=args.seed, max_per_category=args.max_per_category)
    ab_ctx = build_ab_evaluation_contexts(corpus, total_context_char_budget=args.max_context_chars)
    unified_arm_a = ab_ctx["arm_a_context"]
    unified_arm_b = ab_ctx["arm_b_context"]
    offline_retention = evaluate_memory_retention_offline(
        suite,
        full_memory_text=unified_arm_a,
        short_term_text=unified_arm_b,
    )

    report: dict[str, Any] = {
        "suite": suite,
        "context_budget_chars": int(args.max_context_chars),
        "context_budget_audit": ab_ctx["budget_audit"],
        "offline_retention": offline_retention,
        "endpoint_eval": None,
    }
    if args.endpoint_url:
        report["endpoint_eval"] = {
            "full_memory_arm": evaluate_openai_endpoint_on_qa_suite(
                suite=suite,
                context_text=unified_arm_a,
                endpoint_url=args.endpoint_url,
                model=args.model,
                api_key=args.api_key,
                timeout_s=args.timeout_s,
                max_context_chars=args.max_context_chars,
            ),
            "short_term_arm": evaluate_openai_endpoint_on_qa_suite(
                suite=suite,
                context_text=unified_arm_b,
                endpoint_url=args.endpoint_url,
                model=args.model,
                api_key=args.api_key,
                timeout_s=args.timeout_s,
                max_context_chars=args.max_context_chars,
            ),
        }

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "run_dir": suite["run_dir"],
                "game_id": suite["game_id"],
                "total_steps": suite["total_steps"],
                "selected_by_category": suite["selected_counts_by_category"],
                "selected_by_time_span": suite["selected_counts_by_time_span"],
                "offline_persisted_retention_acc": offline_retention["persisted_memory_retention"]["strict_accuracy"],
                "offline_short_term_retention_acc": (offline_retention["short_term_tail_retention"] or {}).get("strict_accuracy"),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
