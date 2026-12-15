"""Read-only CPU harvest of atomic desktop and web matches, including aborted runs."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops, ImageStat

from flywheel.exporter.atomic_sft_packer import (
    _format_raw_attempt_reply,
    _make_sample,
    _resolve_raw_surface_mode,
    canonicalize_v32_prompt_mode_signals,
    strip_mrs_overlay_blocks,
    validate_atomic_sft_reply,
)
from flywheel.exporter.v47_bundle_assembler import (
    _TOOL_CAP_UNION_EXTRACT_RE,
    _holdout_pattern,
    _is_held_out,
)
from flywheel.harvest_m13_v47_campaigns import sanitize_text_zero_secrets_and_advisory, scan_secret_leaks

Row = dict[str, Any]
_RESEARCH = ("epistemic.consult", "epistemic.search")


@dataclass
class Frame:
    path: Path
    digest: str
    blank: str | None
    preview: Image.Image


def _frame(match: Path, turn: Row, side: str, cache: dict[Path, Frame]) -> Frame:
    raw = turn.get(side.lower() + "ScreenshotPath") or turn["observation" + side]["screenshotPath"]
    path = (match / raw).resolve()
    if not path.is_relative_to(match) or path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
        raise ValueError("Expected a local match screenshot")
    if path not in cache:
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            extrema = rgb.getextrema()
            blank = ("white" if min(lo for lo, hi in extrema) >= 250 else
                     "black" if max(hi for lo, hi in extrema) <= 5 else None)
            cache[path] = Frame(path, hashlib.sha256(rgb.tobytes()).hexdigest(), blank, rgb.resize((64, 40)))
    return cache[path]


def _fresh_text(turn: Row) -> set[str]:
    # narrativeEvidence is a rolling window. Old OCR lines are not progress.
    return {n["text"].strip() for n in turn.get("narrativeEvidence", [])
            if n.get("stepIndex") == turn["stepIndex"] and str(n.get("text") or "").strip()}


def _outcome(turn: Row) -> str:
    return (turn.get("metaReflection") or {}).get("semanticOutcomeTag", "")


def _stall_indices(turns: list[Row], frames: list[tuple[Frame, Frame]]) -> set[int]:
    """Remove whole runs of near-identical taps over background animation.

    A scene transition or objective advancement breaks a run. Repeated taps that
    actually page through dialogue have fresh lines on multiple distinct steps.
    """
    stalled: set[int] = set()
    start = 0
    while start < len(turns):
        action = turns[start].get("normalizedAction") or {}
        stop = start
        texts: set[str] = set()
        fresh_steps = 0
        while stop < len(turns) and action.get("op") == "click":
            t = turns[stop]
            other = t.get("normalizedAction") or {}
            if other.get("op") != "click" or _outcome(t) == "advanced":
                break
            if any(k not in action or k not in other or abs(action[k] - other[k]) > 2 for k in ("x", "y")):
                break
            before, after = frames[stop]
            delta = ImageStat.Stat(ImageChops.difference(before.preview, after.preview)).mean
            if sum(delta) / 3 >= 8:
                break
            new = _fresh_text(t) - texts
            fresh_steps += bool(new)
            texts.update(new)
            stop += 1
        length = stop - start
        if length >= 4 and fresh_steps * 2 < length:
            stalled.update(range(start, stop))
        start = max(start + 1, stop)
    return stalled


def _candidate(turn: Row, attempt: Row, before: Frame, episode: str, reason: str) -> Row | None:
    """Use the actual pre-decision prompt, without copying controller or mentor records."""
    if attempt.get("attachedImageCount") != 1 or not attempt.get("userPrompt") or not attempt.get("systemPrompt"):
        return None
    raw = attempt.get("rawOutput", "")
    parsed = validate_atomic_sft_reply(raw, strict_json=True)
    if not parsed.get("ok"):
        return None
    record = parsed["record"]
    cap = attempt.get("toolCapability")
    if cap:
        if record.get("mode") != "tool_call" or record.get("capability") != cap or record.get("input") != attempt.get("toolInput"):
            return None
    elif record.get("mode") != "act" or record.get("action") != (turn.get("chosenPayload") or {}).get("action"):
        return None
    # Never synthesize a rationale or think trace for a direct response.
    think = re.search(r"<think>(.*?)</think>", raw, re.S)
    deep = bool(think and think[1].strip())
    reply = _format_raw_attempt_reply(attempt=attempt, turn=turn, expect_think=False, prompt_mode="v3.2")
    if deep:
        reply = f"{think[0]}\n{reply}"
    system = sanitize_text_zero_secrets_and_advisory(attempt["systemPrompt"])
    user = sanitize_text_zero_secrets_and_advisory(strip_mrs_overlay_blocks(attempt["userPrompt"]))
    union = _TOOL_CAP_UNION_EXTRACT_RE.search(system)
    allowed = union[1].split("|") if union else []
    if cap and cap not in allowed:
        return None
    obs = turn["observationBefore"]
    surface = _resolve_raw_surface_mode(obs)
    meta = {
        "game_id": turn["gameId"], "run_id": episode, "group_key": f"raw:{episode}",
        "step_index": turn["stepIndex"], "attempt_index": attempt["attemptIndex"],
        "source": "wave_raw_turn", "selection_reason": reason, "provenance": "autonomous",
        "prompt_format_version": "v3.2", "diagnostic_policy": "advisory_progress",
        "surface": surface, "coord_space": "pixel", "viewport": obs["viewport"],
        "tier": "tier2_escalated" if deep else "tier1_direct",
        "category": "tool_discipline" if cap else f"tier{2 if deep else 1}_{surface}",
        "subkind": "raw_tool_call" if cap else "raw_step", "allowed_capabilities": allowed,
    }
    if cap:
        meta["expected_capability"] = cap
    row = _make_sample(system_prompt=system, user_text="<image>\n\n" + user.removeprefix("<image>").lstrip(),
                       assistant_reply=reply, images=[str(before.path)], meta=meta)
    row["sample_id"] = f"{episode}:{turn['stepIndex']}:{attempt['attemptIndex']}"
    return canonicalize_v32_prompt_mode_signals(row)[0]


def _summary(wave: Path, run: Path, match: Path, game: str) -> tuple[str, Row]:
    for path in (match / "summary.json", run / "summary.json"):
        if path.is_file():
            summary = json.loads(path.read_text(encoding="utf-8-sig"))
            entry = next((m for m in summary.get("matchSummaries", [])
                          if f"match-{m['matchIndex']:02}" == match.name), {})
            return "summary", {**summary, **entry}
    # Aborted matches often never flush the per-run summary.
    for path in sorted(wave.glob("*_summary.json")):
        for entry in json.loads(path.read_text(encoding="utf-8-sig")).get("runs", []):
            if entry.get("gameId") == game and Path(entry.get("sftRawTurnsPath", "")).parent == match:
                return "wave_summary", entry
    return "raw_only", {}


def _harvest_match(wave: Path, path: Path) -> tuple[list[Row], Row]:
    match, run = path.parent, path.parent.parent
    with path.open(encoding="utf-8-sig") as f:
        turns = [json.loads(line) for line in f if line.strip()]
    if not turns:
        raise ValueError("Empty match")
    game = turns[0]["gameId"]
    source, summary = _summary(wave, run, match, game)
    label = re.match(r"^([a-zA-Z]+\d+)(?:[-_]|$)", run.name)
    tag = label[1].upper() if label else run.name
    held = _holdout_pattern()
    ids = [t.get("sessionId") for t in turns]
    episode = "wave_" + hashlib.sha256(str(ids[0] or match).encode()).hexdigest()[:24]
    report = {"tag": tag, "episode": episode, "steps": len(turns), "summary_source": source,
              "quarantine": None, "action_drops": {}, "tool_drops": {}, "candidates": 0, "kept_steps": 0}

    def quarantine(reason: str) -> tuple[list[Row], Row]:
        report["quarantine"] = reason
        return [], report

    if scan_secret_leaks([tag, game, summary.get("gameId")]):
        report["tag"] = "redacted"
        return quarantine("secret")
    if _is_held_out(summary, path, held) or any(_is_held_out({
        **t, "images": [t.get("beforeScreenshotPath"), t.get("afterScreenshotPath"),
                        t["observationBefore"].get("screenshotPath"), t["observationAfter"].get("screenshotPath")],
    }, path, held) for t in turns):
        return quarantine("zero_shot")
    if (len(set(ids)) != 1 or any(t["gameId"] != game for t in turns) or summary.get("gameId", game) != game
            or summary.get("steps", len(turns)) != len(turns)
            or any(a["stepIndex"] >= b["stepIndex"] for a, b in zip(turns, turns[1:]))):
        return quarantine("inconsistent_match")
    cache: dict[Path, Frame] = {}
    try:
        frames = [(_frame(match, t, "Before", cache), _frame(match, t, "After", cache)) for t in turns]
    except (OSError, KeyError, ValueError):
        return quarantine("missing_or_invalid_frame")
    blank = Counter(f.blank for pair in frames for f in pair if f.blank)
    ui_count = sum(bool(t.get("uiChanged")) for t in turns)
    report.update(game_id=game, frame_references=2 * len(turns), blank_frames=dict(blank),
                  distinct_frames=len({f.digest for f in cache.values()}), ui_changed=ui_count,
                  summary_ui_rate=summary.get("uiChangedRate"), narrative_lines=summary.get("narrativeArchiveLines"),
                  scenes=summary.get("stateGraphScenesCount"),
                  consult_attempts=sum(a.get("toolCapability") == "epistemic.consult"
                                       for t in turns for a in t["llmAttempts"]))
    if sum(blank.values()) == 2 * len(turns):
        return quarantine("blank_" + (next(iter(blank)) if len(blank) == 1 else "mixed"))
    if report["distinct_frames"] == 1 and not ui_count:
        return quarantine("frozen")
    stalled = _stall_indices(turns, frames)
    last_change = max((i for i, (a, b) in enumerate(frames) if a.digest != b.digest), default=-1)
    actions, tools = Counter(), Counter()
    seen, tool_seen = set(), set()
    kept: list[Row] = []
    for i, (t, (before, after)) in enumerate(zip(turns, frames)):
        attempts = t["llmAttempts"]
        blocked = ("secret" if scan_secret_leaks(t) else "blank_frame" if before.blank else
                   "stagnant_click" if i in stalled else None)
        # An executed call is an independent decision. A skipped request, repeated
        # query on the same scene or a permanently frozen tail supplies no positive.
        for a in attempts:
            cap = a.get("toolCapability")
            if cap not in _RESEARCH:
                continue
            receipt = re.search(r"\bstatus\W+([a-z_]+)", a.get("toolOutputSummary", ""), re.I)
            key = (before.digest, cap)
            if blocked or i > last_change:
                tools[blocked or "frozen_tail"] += 1
            elif (a.get("phase") != "tool_call" or not receipt or receipt[1] not in {"observed", "hypotheses_staged"}
                  or a.get("scratchpadLineCount") != 0):
                tools["unconfirmed_or_followup"] += 1
            elif key in tool_seen:
                tools["repeat_scene"] += 1
            elif row := _candidate(t, a, before, episode, cap):
                kept.append(row)
                tool_seen.add(key)
            else:
                tools["invalid_attempt"] += 1
        accepted = [a for a in attempts if a.get("phase") == "accepted_act"]
        key = (before.digest, json.dumps(t.get("normalizedAction"), sort_keys=True), after.digest)
        if blocked:
            actions[blocked] += 1
        elif before.digest == after.digest or after.blank or not t.get("uiChanged"):
            actions["no_change_or_blank"] += 1
        elif _outcome(t) in {"rejected", "no_effect", "returned_to_hub"}:
            actions["negative_outcome"] += 1
        elif len(accepted) != 1 or not t.get("receiptClosed") or not t.get("dispatched"):
            actions["unconfirmed_action"] += 1
        elif any(a.get("toolCapability") in _RESEARCH for a in attempts):
            actions["external_context"] += 1
        elif key in seen:
            actions["repeat_transition"] += 1
        else:
            reason = ("narrative" if _fresh_text(t) else "progress" if t.get("canonicalProgress")
                      else "exploration")
            if row := _candidate(t, accepted[0], before, episode, reason):
                kept.append(row)
                seen.add(key)
            else:
                actions["invalid_attempt"] += 1
    if scan_secret_leaks(kept):
        raise ValueError("Candidate secret gate failed")
    report.update(action_drops=dict(actions), tool_drops=dict(tools), candidates=len(kept),
                  kept_steps=len({r["sash_meta"]["step_index"] for r in kept}),
                  reasons=dict(Counter(r["sash_meta"]["selection_reason"] for r in kept)),
                  stalled_steps=[turns[i]["stepIndex"] for i in sorted(stalled)])
    return kept, report


def harvest_waves(waves: list[Path]) -> tuple[list[Row], list[Row]]:
    candidates, reports = [], []
    for wave in waves:
        paths = sorted(wave.resolve().glob("*/match-*/sft_raw_turns.jsonl"))
        if not paths:
            raise ValueError("Wave contains no atomic matches")
        for path in paths:
            rows, report = _harvest_match(wave, path)
            candidates.extend(rows)
            reports.append(report)
    if len({r["episode"] for r in reports}) != len(reports):
        raise ValueError("Duplicate harvest session")
    return candidates, reports
