"""Read-only CPU harvest of atomic desktop and web matches, including aborted runs."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops, ImageStat

from flywheel.exporter.atomic_sft_packer import (
    _convert_point_to_coord_space,
    _format_raw_attempt_reply,
    _make_sample,
    _resolve_raw_surface_mode,
    audit_atomic_sample_m2_6,
    canonicalize_v32_prompt_mode_signals,
    strip_mrs_overlay_blocks,
    validate_atomic_sft_reply,
)
from flywheel.exporter.v46_bundle_assembler import check_tier_category_think_conflict
from flywheel.exporter.v47_bundle_assembler import (
    _TOOL_CAP_UNION_EXTRACT_RE,
    _dpo_parity_strict_ok,
    _holdout_pattern,
    _is_held_out,
    blank_color,
)
from flywheel.harvest_m13_v47_campaigns import sanitize_text_zero_secrets_and_advisory, scan_secret_leaks

Row = dict[str, Any]
_RESEARCH = ("epistemic.consult", "epistemic.search")


@dataclass
class Frame:
    path: Path
    digest: str
    file_sha: str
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
            blank = blank_color(rgb)
            cache[path] = Frame(path, hashlib.sha256(rgb.tobytes()).hexdigest(),
                                hashlib.sha256(path.read_bytes()).hexdigest(), blank, rgb.resize((64, 40)))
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


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _scene(obs: Row) -> str:
    return str((obs.get("layerV2") or {}).get("sceneKey") or obs.get("sceneKey") or "").strip()


def _evidence(t: Row, before: Frame, after: Frame) -> list[str]:
    # Include outcome frames, even though only the decision frame is a model input.
    keys = {before.file_sha, after.file_sha, "rgb:" + before.digest, "rgb:" + after.digest}
    for obs in (t["observationBefore"], t["observationAfter"]):
        if scene := _scene(obs):
            keys.add("scene:" + _digest([t["gameId"], scene]))
    return sorted(keys)


def _decision_key(t: Row, attempt: Row, before: Frame) -> str:
    """Ignore only the turn counter. Preserve memory, goals, controls and prompt history."""
    obs = t["observationBefore"]
    user = re.sub(r"(?m)^Step \d+ (?=\|)", "Step # ", attempt["userPrompt"], count=1)
    return _digest([
        t["gameId"], _scene(obs), before.digest, t["effectiveGoal"], attempt["systemPrompt"], user,
        {k: obs.get(k) for k in ("viewport", "surfaceMode", "surfaceHash", "elements", "visibleTextBlocks",
                                 "hasActiveDialog", "predicates", "stateFlags", "resourceChannels")},
        {k: t.get(k) for k in ("timelineId", "timelineEpoch", "workingMemoryDigest", "recentActions",
                               "registeredMacros", "evalBefore", "executedTier")},
        (t.get("metaReflection") or {}).get("timelineEpoch"),
    ])


def _matches_dispatch(action: Row, normalized: Row, viewport: Row) -> bool:
    if action == normalized:
        return True
    # Desktop traces store pixel coordinates in the reply and normalized
    # coordinates in the dispatch record. No other target change is allowed.
    expected = dict(action)
    for x, y in (("x", "y"), ("fromX", "fromY"), ("toX", "toY")):
        if x in action and y in action:
            expected[x], expected[y] = _convert_point_to_coord_space(
                action[x], action[y], viewport_w=viewport["width"], viewport_h=viewport["height"],
                coord_space="norm1000")
    return expected == normalized


def _preference_side(t: Row, before: Frame, after: Frame, episode: str, stalled: bool,
                     positive: bool, held: re.Pattern[str]) -> tuple[Row | None, str]:
    """Only compare closed, unassisted decisions. Never repair a missing answer."""
    attempts = t["llmAttempts"]
    if before.blank or after.blank:
        return None, "blank_frame"
    if scan_secret_leaks(t):
        return None, "secret"
    if held.search(unicodedata.normalize("NFKC", json.dumps(t, ensure_ascii=False)).casefold()):
        return None, "zero_shot"
    if (len(attempts) != 1 or t.get("toolScratchpad") or attempts[0].get("toolCapability")
            or attempts[0].get("scratchpadLineCount", 0) != 0):
        return None, "assisted_or_retry"
    a = attempts[0]
    if (a.get("phase") != "accepted_act" or t.get("dispatched") is not True or t.get("receiptClosed") is not True
            or t.get("auditRejectedCount", 0) or t.get("unexpectedEffects")):
        return None, "unconfirmed_action"
    if not t.get("effectiveGoal") or not t.get("sessionId") or not t.get("gameId"):
        return None, "missing_context"
    if t.get("promptFormatVersion") != "v3.2":
        return None, "protocol"
    raw = a.get("rawOutput", "")
    if re.search(r"epistemic\.(?:search|consult)|external_hypothesis|\[External Evidence\]",
                 "\n".join([raw, a.get("userPrompt", ""), t.get("workingMemoryDigest") or ""]), re.I):
        return None, "external_context"
    if positive:
        if (stalled or t.get("progressClassification") != "canonical_progress"
                or _outcome(t) not in {"advanced", "accepted"} or not t.get("uiChanged")
                or t.get("physicalUiChanged") is False or before.digest == after.digest):
            return None, "unproven_progress"
    elif (t.get("canonicalProgress") is not False or t.get("progressClassification") == "canonical_progress"
          or _fresh_text(t) or _outcome(t) in {"advanced", "accepted"}
          or not (_outcome(t) == "rejected" or (_outcome(t) == "no_effect" and before.digest == after.digest)
                  or (stalled and _outcome(t) == "pending"))):
        return None, "unproven_negative"
    row = _candidate(t, a, before, episode, "same_context_progress")
    if row is None:
        return None, "invalid_attempt"
    obs = t["observationBefore"]
    vp = obs["viewport"]
    refs = [e["ref"] for e in obs.get("elements", []) if e.get("ref") and not e.get("disabled")]
    parsed = validate_atomic_sft_reply(
        raw, strict_json=True, prompt_mode="v3.2", coord_space="pixel", viewport=(vp["width"], vp["height"]),
        valid_refs=refs, expect_think=row["sash_meta"]["tier"] == "tier2_escalated",
        min_think_chars=180, max_think_chars=750,
    )
    if not parsed.get("ok"):
        return None, "protocol"
    record = parsed["record"]
    action = record["action"]
    normalized = t.get("normalizedAction") or {}
    if (not _matches_dispatch(action, normalized, vp) or action.get("op") == "wait"
            or t.get("executedTier", row["sash_meta"]["tier"]) != row["sash_meta"]["tier"]
            or a.get("enableThinking", parsed["has_think"]) != parsed["has_think"]
            or a.get("parsedDecision", record) != record or (t.get("chosenPayload") or {}).get("kind", "act") != "act"
            or not record.get("rationale") or record.get("goalStatus") not in ("in_progress", "achieved")
            or not isinstance(record.get("memoryNotes"), list)
            or record.get("memoryNotes") != t.get("memoryNotesWritten", [])):
        return None, "decision_mismatch"
    # _candidate may normalize JSON for SFT. DPO preserves the actual reply verbatim.
    row["messages"][-1]["content"] = raw
    row["sash_meta"].update(valid_refs=refs, wave_evidence=_evidence(t, before, after))
    if not audit_atomic_sample_m2_6(row)["ok"] or not check_tier_category_think_conflict(row)["ok"]:
        return None, "protocol"
    return {
        "row": row, "context": _decision_key(t, a, before), "action": action, "normalized": normalized,
        "source": {"episode": episode, "step": t["stepIndex"], "attempt": a["attemptIndex"],
                   "before_sha256": before.file_sha, "after_sha256": after.file_sha,
                   "outcome": _outcome(t), "canonical_progress": positive, "stalled": stalled,
                   "reply_sha256": hashlib.sha256(raw.encode()).hexdigest()},
    }, ""


def _mine_preferences(turns: list[Row], frames: list[tuple[Frame, Frame]], stalled: set[int],
                      kept: list[Row], report: Row, held: re.Pattern[str]) -> list[Row]:
    # Pair within a single episode, which keeps both sides under the same atomic split key.
    admitted = {r["sash_meta"]["step_index"] for r in kept if r["sash_meta"]["subkind"] == "raw_step"}
    sides: dict[str, dict[str, list[Row]]] = {}
    drops, pair_drops = Counter(), Counter()
    for i, (t, (before, after)) in enumerate(zip(turns, frames)):
        positive = t.get("canonicalProgress") is True
        if positive and t["stepIndex"] not in admitted:
            drops["sft_quality_gate"] += 1
            continue
        side, why = _preference_side(t, before, after, report["episode"], i in stalled, positive, held)
        if side is None:
            drops[why] += 1
            continue
        group = sides.setdefault(side["context"], {"chosen": [], "rejected": []})
        group["chosen" if positive else "rejected"].append(side)

    pairs = []
    discovered = 0
    for context, group in sides.items():
        good, bad = group["chosen"], group["rejected"]
        if not good or not bad:
            drops["no_matching_negative" if good else "no_matching_positive"] += len(good or bad)
            continue
        discovered += 1
        # Contradictory labels for the same executed action invalidate this context.
        if any(c["action"] == r["action"] or c["normalized"] == r["normalized"] for c in good for r in bad):
            pair_drops["conflicting_action"] += 1
            continue
        c, r = good[0], bad[0]
        row = c["row"]
        meta = row.pop("sash_meta")
        meta.update(source="wave_preference", dpo_kind="same_context_progress", decision_context=context,
                    chosen=c["source"], rejected=r["source"],
                    wave_evidence=sorted(set(meta["wave_evidence"] + r["row"]["sash_meta"]["wave_evidence"])))
        row.update(dpo_meta=meta, sample_id=f"pref:{report['episode']}:{context}",
                   rejected_response=r["row"]["messages"][-1]["content"])
        if not _dpo_parity_strict_ok(row) or not audit_atomic_sample_m2_6(row, expect_dpo=True)["ok"]:
            pair_drops["pair_protocol"] += 1
            continue
        pairs.append(row)
        drops["redundant_side"] += len(good) + len(bad) - 2
    report["dpo"].update(discovered=discovered, candidates=len(pairs), pair_drops=dict(pair_drops),
                         side_drops={k: n for k, n in drops.items() if n},
                         eligible_sides={k: sum(len(g[k]) for g in sides.values()) for k in ("chosen", "rejected")})
    return pairs


def _summary(wave: Path, run: Path, match: Path, game: str) -> tuple[str, Row]:
    for path in (match / "summary.json", run / "summary.json", match / "match-summary.json"):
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
    label = re.match(r"^([a-zA-Z]+\d+(?:[-_]v\d+)?)(?:[-_]|$)", run.name, re.I)
    tag = label[1].upper() if label else run.name
    held = _holdout_pattern()
    ids = [t.get("sessionId") for t in turns]
    episode = "wave_" + hashlib.sha256(str(ids[0] or match).encode()).hexdigest()[:24]
    report = {"tag": tag, "episode": episode, "steps": len(turns), "summary_source": source,
              "quarantine": None, "action_drops": {}, "tool_drops": {}, "candidates": 0, "kept_steps": 0,
              "dpo": {"discovered": 0, "candidates": 0, "side_drops": {}, "pair_drops": {}}}

    def quarantine(reason: str) -> tuple[list[Row], Row]:
        report["quarantine"] = reason
        report["dpo"]["side_drops"][reason] = len(turns)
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
    by_step = {t["stepIndex"]: _evidence(t, *pair) for t, pair in zip(turns, frames)}
    for row in kept:
        meta = row["sash_meta"]
        meta["wave_evidence"] = by_step[meta["step_index"]]
    pairs = _mine_preferences(turns, frames, stalled, kept, report, held)
    if scan_secret_leaks(kept + pairs):
        raise ValueError("Candidate secret gate failed")
    report.update(action_drops=dict(actions), tool_drops=dict(tools), candidates=len(kept),
                  kept_steps=len({r["sash_meta"]["step_index"] for r in kept}),
                  reasons=dict(Counter(r["sash_meta"]["selection_reason"] for r in kept)),
                  stalled_steps=[turns[i]["stepIndex"] for i in sorted(stalled)])
    return kept + pairs, report


def harvest_waves(waves: list[Path], *, completed_matches: tuple[Path, ...] = ()) -> tuple[list[Row], list[Row]]:
    candidates, reports = [], []
    seen_contexts = set()
    inputs = []
    for wave in waves:
        paths = sorted(wave.resolve().glob("*/match-*/sft_raw_turns.jsonl"))
        if not paths:
            raise ValueError("Wave contains no atomic matches")
        inputs.extend((wave, p) for p in paths)
    for match in completed_matches:
        # A live wave is never globbed. Require a terminal match entry in a
        # finalized summary before opening even the first byte of its raw log.
        final = next((p for p in (match / "match-summary.json", match / "summary.json",
                                  match.parent / "summary.json") if p.is_file()), None)
        if final is None:
            raise ValueError("Completed match requires a final summary")
        summary = json.loads(final.read_text(encoding="utf-8-sig"))
        if "matchSummaries" in summary:
            summary = next((m for m in summary["matchSummaries"] if f"match-{m['matchIndex']:02}" == match.name), {})
        if (summary.get("outcome") in (None, "", "running", "pending", "in_progress", "partial_in_progress")
                or not isinstance(summary.get("steps"), int) or summary["steps"] <= 0):
            raise ValueError("Completed match requires a final summary")
        inputs.append((match.parent.parent, match.resolve() / "sft_raw_turns.jsonl"))
    sessions: dict[str, list[Path]] = {}
    for wave, path in inputs:
        rows, report = _harvest_match(wave, path)
        episode = report["episode"]
        earlier = sessions.setdefault(episode, [])
        if earlier:
            # A collector may reuse its session ID on a subsequent run. Only
            # distinguish disjoint recorded time intervals, retaining the SAME
            # episode split key and never pairing across the two captures.
            game, start, end = _capture_interval(path)
            for previous in earlier:
                old_game, old_start, old_end = _capture_interval(previous)
                if old_game != game or not (end < old_start or start > old_end):
                    raise ValueError("Duplicate or overlapping harvest session")
            capture = _digest([episode, start.isoformat(), end.isoformat()])[:24]
            report["capture_id"] = capture
            for row in rows:
                row["sample_id"] += ":" + capture
                meta = row.get("sash_meta") or row["dpo_meta"]
                meta["capture_id"] = capture
                if "dpo_meta" in row:
                    for side in ("chosen", "rejected"):
                        meta[side]["capture_id"] = capture
        earlier.append(path)
        for row in rows:
            context = row.get("dpo_meta", {}).get("decision_context")
            if context and context in seen_contexts:
                stats = report["dpo"]
                stats["pair_drops"]["repeat_context"] = stats["pair_drops"].get("repeat_context", 0) + 1
                stats["candidates"] -= 1
                continue
            if context:
                seen_contexts.add(context)
            candidates.append(row)
        reports.append(report)
    return candidates, reports


def _capture_interval(path: Path) -> tuple[str, datetime, datetime]:
    with path.open(encoding="utf-8-sig") as f:
        records = (json.loads(line) for line in f if line.strip())
        first = next(records)
        last = first
        for last in records:
            pass
    try:
        start = datetime.fromisoformat(first["observationBefore"]["capturedAt"])
        end = datetime.fromisoformat(last["observationAfter"]["capturedAt"])
    except (KeyError, ValueError, TypeError) as exc:
        raise ValueError("Duplicate harvest session without capture times") from exc
    if not start.tzinfo or not end.tzinfo or end < start:
        raise ValueError("Duplicate harvest session with invalid capture times")
    return first["gameId"], start, end
