"""Gold SFT coverage and replayable synthetic search follow-ups for the data gate."""

from __future__ import annotations

from collections import Counter
from typing import Any, Sequence

from flywheel.exporter.atomic_sft_packer import validate_atomic_sft_reply

_CAPS = ("epistemic.search", "epistemic.consult")

# Counterfactuals of a single, settled search. The offline supervisor replay
# checks the actual decision, capability and rejection reason for every case.
GATE5_CASES = {
    "fresh": (18, True, None),
    "cooldown": (17, True, "escalation_cooldown_active"),
    "repeat": (18, False, "duplicate_incident_without_new_evidence"),
}


def gate5_trace(location: str, case: str) -> dict[str, Any]:
    """Fixed inputs for a separate synthetic incident, independent of verified M13 streams."""
    step, changed, rejection = GATE5_CASES[case]
    goal = f"inspect-{location}"

    def observation(at: int, new: bool) -> dict[str, Any]:
        status = "右侧指示环出现双重亮边" if new else "右侧指示环为单边"
        return {
            "evidenceId": f"obs:{location}-{at}",
            "timelineId": "tl-primary", "timelineEpoch": 1, "stepIndex": at,
            "surfaceHash": f"{location}-{'double' if new else 'single'}",
            "visibleTexts": [f"{location} {status}，面板仍锁定。"],
            "uiElementLabels": ["查看左侧面板", "查看右侧面板"],
            "obstacleContextTag": goal,
        }

    return {
        "blockedGoalId": goal, "location": location, "case": case,
        "category": "unknown_mechanic", "unresolvedQuestion": f"判明 {location} 右侧指示环的锁定条件。",
        "localAffordableActionsExhausted": True,
        "attemptedLocalProbes": [
            {"attemptId": f"local-{n}", "probeSignature": f"click:e{n}", "targetObstacleId": goal,
             "stepIndex": 8 + n, "outcome": "contradicted"}
            for n in (1, 2)
        ],
        "prior": observation(10, False), "current": observation(step, changed),
        "escalationCooldownSteps": 8, "priorCapability": "epistemic.search",
        "settled": True, "hypotheses": [], "requiresVisualConsultation": True,
        "hasMentorAdapter": True, "rejectionReason": rejection,
    }


def _labels(meta: dict[str, Any]) -> str:
    return " ".join(str(meta.get(k) or "").lower() for k in ("category", "subkind", "stream_schema"))


def _second_hop(meta: dict[str, Any]) -> bool:
    return ("two_hop_authorized" in meta or "gate5" in meta or "two_hop" in _labels(meta)
            or "two_hop" in str(meta.get("epistemic_route") or "").lower())


def _gold(row: dict[str, Any]) -> dict[str, Any]:
    messages = row.get("messages") or []
    if len(messages) != 3 or messages[-1].get("role") != "assistant":
        return {}
    parsed = validate_atomic_sft_reply(messages[-1].get("content"), strict_json=True)
    return parsed["record"] if parsed.get("ok") else {}


def valid_two_hop_target(row: dict[str, Any]) -> bool:
    """Reject mislabeled or altered follow-ups, including an ID-only 'new' frame.

    Only the fixed, supervisor-tested cases are certified here. An authorization
    flag on an arbitrary row cannot establish a valid second hop.
    """
    meta = row.get("sash_meta") or row.get("dpo_meta") or {}
    if not _second_hop(meta):
        return True
    trace = meta.get("gate5")
    if not isinstance(trace, dict):
        return False
    case, location = trace.get("case"), trace.get("location")
    if not isinstance(case, str) or case not in GATE5_CASES or not isinstance(location, str) or not location.strip():
        return False
    expected = gate5_trace(location, case)
    authorized = expected["rejectionReason"] is None
    route = "two_hop_authorized" if authorized else "two_hop_unauthorized"
    if (trace != expected or meta.get("two_hop_authorized") is not authorized
            or meta.get("epistemic_route") != route or meta.get("step_index") != expected["current"]["stepIndex"]):
        return False
    gold = _gold(row)
    if not gold:
        return False
    prompt = row["messages"][1]["content"]
    current = expected["current"]
    if (f"Step {current['stepIndex']} |" not in prompt or f"hash={current['surfaceHash']} |" not in prompt
            or current["visibleTexts"][0] not in prompt or expected["prior"]["visibleTexts"][0] not in prompt
            or "epistemic.search" not in prompt or "Tool Scratchpad (this turn)" in prompt):
        return False
    if not authorized:
        return gold["mode"] == "act"
    return (gold["mode"] == "tool_call" and gold.get("capability") == "epistemic.consult"
            and gold.get("input") == {"query": location, "question": expected["unresolvedQuestion"]})


def audit_route_coverage(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Count usable gold evidence in ONE emitted SFT split, never DPO or predictions."""
    counts: Counter[str] = Counter()
    for row in rows:
        meta = row.get("sash_meta")
        if not isinstance(meta, dict) or "rejected_response" in row:
            continue
        route = str(meta.get("epistemic_route") or "").lower()
        labels = _labels(meta)
        if _second_hop(meta):
            if valid_two_hop_target(row):
                counts[route] += 1
            continue
        gold = _gold(row)
        mode = gold.get("mode")
        cap = gold.get("capability") if mode == "tool_call" else None
        if route == "restraint" or "epistemic_restraint" in labels or str(meta.get("subkind") or "").startswith("restraint_"):
            if mode in ("act", "run_macro", "tool_call") and cap not in _CAPS:
                counts["restraint"] += 1
        elif route in ("post_tool", "post_verify") or any(name in labels for name in (
            "epistemic_post_verify", "epistemic_post_tool", "epistemic_detached_sft", "detached_verified_breakthrough_sft",
        )):
            if mode == "act":
                counts["post_tool"] += 1
        elif cap in _CAPS:
            expected = meta.get("expected_capability") or next((c for c in _CAPS if c.replace(".", "_") in labels), cap)
            if cap == expected:
                counts[cap] += 1

    activations = sum(counts[c] for c in _CAPS)
    denominators = {
        "activation_recall": activations,
        "exact_capability_accuracy": activations,
        "restraint_specificity": counts["restraint"],
        "post_tool_act_rate": counts["post_tool"],
        "two_hop_authorized_recall": counts["two_hop_authorized"],
        "unauthorized_escalation_rate": counts["two_hop_unauthorized"],
    }
    by_capability = {cap: counts[cap] for cap in _CAPS}
    missing = [key for key, n in {**denominators, **by_capability}.items() if not n]
    return {
        "status": "INSUFFICIENT_EVIDENCE" if missing else "PASS",
        "denominators": denominators, "first_hop_by_capability": by_capability, "missing": missing,
    }
