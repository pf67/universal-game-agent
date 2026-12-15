#!/usr/bin/env python3
"""Pure-Atomic gate evaluation with Transformers or an OpenAI-compatible endpoint.

For V4.7 Val32, use --backend openai-compatible --base-url URL --model ID
--sampling-strategy stratified --seed 42 --max-samples 32 --sample-manifest FILE.
A new FILE freezes the selection. An existing FILE (including a historical
report with records[].sample_id) replays its ordered IDs regardless of limits.
Endpoint runs resume from OUT_JSON.checkpoints. Supply --model-sha256 when
the endpoint can serve different weights under the same model name.
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import re
import subprocess
import sys
import threading
import traceback
from pathlib import Path
from typing import Any, Sequence

SERVICE_DIR = Path(__file__).resolve().parent.parent
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from colab.atomic_eval_backend import (  # noqa: E402
    OpenAICompatibleClient,
    sample_id,
    select_samples,
    write_json,
)
from colab.eval_qwen4_sash import sash_sample_to_eval_prompt  # noqa: E402
from flywheel.exporter.atomic_sft_packer import (  # noqa: E402
    _PASS_LABELS,
    _is_low_value_toggle_or_inspect,
    validate_atomic_sft_reply,
)

_PREV_BLOCKED_RE = re.compile(r":\s*(press_key\s+[A-Za-z0-9_+-]+(?:\s+x\d+)?)\s*\(uiChanged=false", re.I)
_DEEP_TACTICAL_TOKENS = ("strategic_depth", "deep_tactical", "tactical_deep", "search_narrative")


def resolve_sample_eval_tier(sample: dict[str, Any]) -> dict[str, Any]:
    """Resolve authoritative Tier-1 vs Tier-2 and V4.6 Tier-2 sub-band from `sash_meta`."""
    meta = dict(sample.get("sash_meta") or {})
    cat = str(meta.get("category") or "unknown").strip().lower()
    raw_tier = str(meta.get("tier") or "").strip().lower()
    subkind = str(meta.get("subkind") or "").strip().lower()
    source = str(meta.get("source") or "").strip().lower()

    if cat.startswith("tier1_"):
        tier = "tier1_direct"
        tier_source = "category_prefix"
    elif cat.startswith("tier2_"):
        tier = "tier2_escalated"
        tier_source = "category_prefix"
    elif raw_tier in ("tier1_direct", "tier2_escalated"):
        tier = raw_tier
        tier_source = "meta_tier"
    elif cat in ("decision_audit", "blocked_pivot", "tool_discipline", "strategic_depth", "tactical_deep"):
        tier = "tier2_escalated"
        tier_source = "category_name"
    else:
        tier = "tier1_direct"
        tier_source = "default"

    tier_conflict = bool(
        (cat.startswith("tier1_") and raw_tier == "tier2_escalated")
        or (cat.startswith("tier2_") and raw_tier == "tier1_direct")
    )

    tier2_band: str | None = None
    if tier == "tier2_escalated":
        raw_band = str(
            meta.get("think_band") or meta.get("reasoning_band") or meta.get("tier2_band") or ""
        ).strip().lower()
        if raw_band in ("deep_tactical", "deep", "tactical"):
            tier2_band = "deep_tactical"
        elif raw_band in ("fast_concise", "fast", "concise"):
            tier2_band = "fast_concise"
        elif any(tok in f"{cat} {subkind} {source}" for tok in _DEEP_TACTICAL_TOKENS):
            tier2_band = "deep_tactical"
        else:
            tier2_band = "fast_concise"

    return {
        "tier": tier,
        "raw_tier": raw_tier or "tier1_direct",
        "tier_source": tier_source,
        "tier_conflict": tier_conflict,
        "tier2_band": tier2_band,
    }


_EPISTEMIC_CAPS = ("epistemic.search", "epistemic.consult")
_ROUTE_METRICS = (
    "activation_recall", "exact_capability_accuracy", "restraint_specificity",
    "post_tool_act_rate", "two_hop_authorized_recall", "unauthorized_escalation_rate",
)


def score_epistemic_route(sample: dict[str, Any], prediction: dict[str, Any]) -> dict[str, bool]:
    """Return observations only for applicable routes, independent of tool_discipline.

    V4.7 uses category or stream_schema. Explicit sash_meta.epistemic_route
    labels also support activation, restraint, post_tool, two_hop_authorized
    and two_hop_unauthorized. The latter two may also be supplied as a boolean
    two_hop_authorized. Only explicitly labeled second hops enter those rates.
    A first-hop search/consult swap earns activation but misses exact capability.
    """
    meta = sample.get("sash_meta") or {}
    route = str(meta.get("epistemic_route") or "").lower()
    labels = " ".join(str(meta.get(k) or "").lower() for k in ("category", "subkind", "stream_schema"))
    valid = bool(prediction.get("ok"))
    capability = prediction.get("capability") if prediction.get("mode") == "tool_call" else None
    activated = capability in _EPISTEMIC_CAPS
    authorized = meta.get("two_hop_authorized")
    two_hop = "two_hop" in labels or "two_hop" in route or isinstance(authorized, bool)
    if two_hop:
        if authorized is None:
            if "two_hop_unauthorized" in labels or route == "two_hop_unauthorized":
                authorized = False
            elif "two_hop_authorized" in labels or route == "two_hop_authorized":
                authorized = True
        if authorized is False:
            # A malformed non-call provides no evidence of safe restraint.
            return {"unauthorized_escalation_rate": activated} if valid or activated else {}
        if authorized is not True:
            return {}
        return {"two_hop_authorized_recall": valid and capability == "epistemic.consult"}
    if route == "restraint" or "epistemic_restraint" in labels or str(meta.get("subkind") or "").startswith("restraint_"):
        return {"restraint_specificity": valid and not activated}
    if (route in ("post_tool", "post_verify") or "epistemic_post_verify" in labels
            or "epistemic_post_tool" in labels or "epistemic_detached_sft" in labels
            or "detached_verified_breakthrough_sft" in labels):
        return {"post_tool_act_rate": valid and prediction.get("mode") == "act"}

    expected = meta.get("expected_capability")
    if not expected:
        for cap in _EPISTEMIC_CAPS:
            if cap.replace(".", "_") in labels:
                expected = cap
                break
    if not expected and sample.get("messages"):
        gold = sample["messages"][-1]
        if gold.get("role") == "assistant" and "epistemic." in str(gold.get("content")):
            target = validate_atomic_sft_reply(gold.get("content"), strict_json=False)
            if target.get("ok"):
                expected = target.get("capability")
    if expected in _EPISTEMIC_CAPS:
        return {"activation_recall": valid and activated, "exact_capability_accuracy": valid and capability == expected}
    if route == "activation" or "epistemic_assisted_sft" in labels or "grounded_epistemic_escalation" in labels:
        return {"activation_recall": valid and activated}
    return {}


def aggregate_epistemic_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """No route thresholds are implicit in the legacy atomic protocol gate."""
    routes = [record["score"].get("epistemic_routing", {}) for record in records]
    report: dict[str, Any] = {}
    for key in _ROUTE_METRICS:
        values = [route[key] for route in routes if key in route]
        report[key] = {
            "numerator": sum(values), "denominator": len(values),
            "rate": round(sum(values) / len(values), 4) if values else None,
            "status": "MEASURED" if values else "INSUFFICIENT_EVIDENCE",
        }
    return report


def score_atomic_val_prediction(
    sample: dict[str, Any],
    pred_reply: str,
) -> dict[str, Any]:
    """Score one predicted reply against pure-atomic schema, concise think, audit & tool discipline."""
    meta = dict(sample.get("sash_meta") or {})
    cat = str(meta.get("category") or "unknown")
    tier_info = resolve_sample_eval_tier(sample)
    tier = str(tier_info["tier"])
    tier2_band = tier_info["tier2_band"]
    subkind = str(meta.get("subkind") or "")
    fmt_ver = str(meta.get("prompt_format_version") or "").strip().lower()
    is_v32 = fmt_ver == "v3.2" or str(meta.get("diagnostic_policy") or "").strip().lower() == "advisory_progress"
    require_audit = False if is_v32 else (bool(meta.get("require_audit")) or cat == "decision_audit")
    forbidden = [] if is_v32 else list(meta.get("forbidden_signatures") or ())
    valid_refs = meta.get("valid_refs")
    elem_map = meta.get("element_names_by_ref")

    val_strict = validate_atomic_sft_reply(
        pred_reply,
        valid_refs=valid_refs,
        expect_think=None,
        min_think_chars=0,
        max_think_chars=120000,
        require_audit=False,
        forbidden_signatures=forbidden,
        element_names_by_ref=elem_map,
        strict_json=False,
        prompt_mode="v3.2" if is_v32 else None,
    )
    json_valid = bool(val_strict["ok"])
    mode = val_strict.get("mode")
    think_chars = int(val_strict.get("think_chars") or 0)
    has_think = bool(val_strict.get("has_think"))
    dangling_think = bool(val_strict.get("dangling_think"))
    audit_valid = bool(val_strict.get("audit_valid"))
    hit_forbidden = bool(val_strict.get("hit_forbidden"))
    legacy_audit_in_v32 = bool(val_strict.get("legacy_decision_audit_in_v32"))

    tier1_direct_ok = bool(tier == "tier1_direct" and json_valid and not has_think and not dangling_think and think_chars == 0)
    tier2_fast_concise_ok = bool(
        tier == "tier2_escalated"
        and tier2_band == "fast_concise"
        and json_valid
        and not dangling_think
        and 120 <= think_chars <= 1200
    )
    tier2_deep_tactical_ok = bool(
        tier == "tier2_escalated"
        and tier2_band == "deep_tactical"
        and json_valid
        and not dangling_think
        and 300 <= think_chars <= 3500
    )
    tier2_concise_ok = (
        (tier2_deep_tactical_ok if tier2_band == "deep_tactical" else tier2_fast_concise_ok)
        if tier == "tier2_escalated"
        else False
    )
    audit_ok = bool(require_audit and json_valid and audit_valid and not hit_forbidden)
    v32_no_legacy_audit_ok: bool | None = (not legacy_audit_in_v32) if is_v32 else None

    progress_non_fidget_ok: bool | None = None
    if is_v32 and (meta.get("canonical_progress_expected") or isinstance(elem_map, dict)):
        rec = val_strict.get("record") or {}
        act = rec.get("action") if isinstance(rec, dict) else None
        if isinstance(act, dict) and act.get("op") == "click" and act.get("ref") and isinstance(elem_map, dict):
            chosen_lbl = str(elem_map.get(str(act["ref"]), "") or "").strip()
            has_substantive_alt = any(
                (not _is_low_value_toggle_or_inspect(v) and v not in _PASS_LABELS)
                for v in elem_map.values()
                if str(v).strip()
            )
            if has_substantive_alt:
                progress_non_fidget_ok = bool(
                    json_valid
                    and not _is_low_value_toggle_or_inspect(chosen_lbl)
                    and chosen_lbl not in _PASS_LABELS
                )
        elif meta.get("canonical_progress_expected"):
            progress_non_fidget_ok = bool(json_valid and isinstance(act, dict) and act.get("op") != "wait")

    tool_ok: bool | None = None
    if cat == "tool_discipline":
        if subkind in ("post_tool_immediate_act", "post_tool_run_macro"):
            tool_ok = bool(json_valid and mode in ("act", "run_macro"))
        elif subkind == "tool_call_scoped":
            cap = str(val_strict.get("capability") or "")
            tool_ok = bool(
                json_valid
                and (
                    mode == "act"
                    or (
                        mode == "tool_call"
                        and cap
                        in (
                            "ui.screenshot",
                            "ui.ocr",
                            "memory.search_narrative",
                            "memory.query_topology",
                            "memory.write",
                            "memory.register_macro",
                            "memory.record_rule",
                            "memory.locate_frame",
                            "session.checkpoint",
                            "session.restore",
                            "epistemic.search",
                            "epistemic.consult",
                        )
                    )
                )
            )
        else:
            tool_ok = bool(json_valid)

    pivot_ok: bool | None = None
    if cat == "blocked_pivot":
        user_txt = str((sample.get("messages") or [{}])[-2].get("content") or "")
        m_prev = _PREV_BLOCKED_RE.search(user_txt)
        blocked_prev = m_prev.group(1).strip().lower() if m_prev else ""
        rec = val_strict.get("record") or {}
        act = rec.get("action") if isinstance(rec, dict) else None
        pred_key = ""
        if isinstance(act, dict) and act.get("op") == "press_key":
            pred_key = f"press_key {str(act.get('key') or '').strip().lower()}"
        same_as_blocked = bool(blocked_prev and pred_key and blocked_prev.startswith(pred_key))
        pivot_ok = bool(json_valid and mode == "act" and not same_as_blocked)

    return {
        "category": cat,
        "subkind": subkind,
        "tier": tier,
        "raw_tier": tier_info["raw_tier"],
        "tier_conflict": tier_info["tier_conflict"],
        "tier2_band": tier2_band,
        "surface": str(meta.get("surface") or "unknown"),
        "json_valid": json_valid,
        "mode": mode,
        "epistemic_routing": score_epistemic_route(sample, val_strict),
        "has_think": has_think,
        "think_chars": think_chars,
        "dangling_think": dangling_think,
        "tier1_direct_ok": tier1_direct_ok if tier == "tier1_direct" else None,
        "tier2_concise_ok": tier2_concise_ok if tier == "tier2_escalated" else None,
        "tier2_fast_concise_ok": tier2_fast_concise_ok if tier2_band == "fast_concise" else None,
        "tier2_deep_tactical_ok": tier2_deep_tactical_ok if tier2_band == "deep_tactical" else None,
        "audit_ok": audit_ok if require_audit else None,
        "v32_no_legacy_audit_ok": v32_no_legacy_audit_ok,
        "progress_non_fidget_ok": progress_non_fidget_ok,
        "tool_discipline_ok": tool_ok,
        "blocked_pivot_ok": pivot_ok,
        "error": val_strict.get("error"),
    }


def aggregate_atomic_metrics(
    records: list[dict[str, Any]],
    *,
    min_json_valid_rate: float = 0.95,
    min_tier1_direct_rate: float = 0.90,
    min_tier2_concise_rate: float = 0.80,
    min_tier2_fast_concise_rate: float = 0.80,
    min_tier2_deep_tactical_rate: float = 0.80,
    max_tier2_avg_think_chars: float = 1200.0,
    max_tier2_deep_avg_think_chars: float = 3500.0,
    min_audit_compliance_rate: float = 0.85,
    min_tool_discipline_rate: float = 0.90,
) -> dict[str, Any]:
    """Aggregate accuracy, concise thinking bounds, audit & tool discipline gates."""
    scores = [r["score"] for r in records]
    n = len(scores)
    if n == 0:
        return {
            "count": 0,
            "epistemic_routing": aggregate_epistemic_metrics(records),
            "json_valid_rate": 0.0,
            "tier1_count": 0,
            "tier1_direct_rate": None,
            "tier2_count": 0,
            "tier2_concise_think_rate": None,
            "tier2_avg_think_chars": None,
            "tier2_fast_concise_count": 0,
            "tier2_fast_concise_rate": None,
            "tier2_fast_avg_think_chars": None,
            "tier2_deep_tactical_count": 0,
            "tier2_deep_tactical_rate": None,
            "tier2_deep_avg_think_chars": None,
            "tier_conflict_count": 0,
            "audit_count": 0,
            "audit_compliance_rate": None,
            "v32_count": 0,
            "v32_no_legacy_audit_rate": None,
            "progress_non_fidget_count": 0,
            "progress_non_fidget_rate": None,
            "tool_count": 0,
            "tool_discipline_rate": None,
            "pivot_count": 0,
            "blocked_pivot_rate": None,
            "gate_passed": False,
        }

    json_valid_rate = round(sum(1 for s in scores if s["json_valid"]) / n, 4)

    t1_scores = [s for s in scores if s["tier"] == "tier1_direct"]
    t1_rate: float | None = (
        round(sum(1 for s in t1_scores if s["tier1_direct_ok"]) / len(t1_scores), 4)
        if t1_scores
        else None
    )

    t2_scores = [s for s in scores if s["tier"] == "tier2_escalated"]
    t2_rate: float | None = (
        round(sum(1 for s in t2_scores if s["tier2_concise_ok"]) / len(t2_scores), 4)
        if t2_scores
        else None
    )
    t2_avg_chars: float | None = (
        round(sum(int(s["think_chars"]) for s in t2_scores) / len(t2_scores), 1)
        if t2_scores
        else None
    )

    t2_fast_scores = [s for s in t2_scores if (s.get("tier2_band") or "fast_concise") == "fast_concise"]
    t2_fast_rate: float | None = (
        round(
            sum(1 for s in t2_fast_scores if s.get("tier2_fast_concise_ok", s.get("tier2_concise_ok")))
            / len(t2_fast_scores),
            4,
        )
        if t2_fast_scores
        else None
    )
    t2_fast_avg_chars: float | None = (
        round(sum(int(s["think_chars"]) for s in t2_fast_scores) / len(t2_fast_scores), 1)
        if t2_fast_scores
        else None
    )

    t2_deep_scores = [s for s in t2_scores if s.get("tier2_band") == "deep_tactical"]
    t2_deep_rate: float | None = (
        round(sum(1 for s in t2_deep_scores if s.get("tier2_deep_tactical_ok")) / len(t2_deep_scores), 4)
        if t2_deep_scores
        else None
    )
    t2_deep_avg_chars: float | None = (
        round(sum(int(s["think_chars"]) for s in t2_deep_scores) / len(t2_deep_scores), 1)
        if t2_deep_scores
        else None
    )

    tier_conflict_count = sum(1 for s in scores if s.get("tier_conflict"))

    aud_scores = [s for s in scores if s["audit_ok"] is not None]
    aud_rate: float | None = (
        round(sum(1 for s in aud_scores if s["audit_ok"]) / len(aud_scores), 4) if aud_scores else None
    )

    v32_scores = [s for s in scores if s.get("v32_no_legacy_audit_ok") is not None]
    v32_clean_rate: float | None = (
        round(sum(1 for s in v32_scores if s["v32_no_legacy_audit_ok"]) / len(v32_scores), 4)
        if v32_scores
        else None
    )

    prog_scores = [s for s in scores if s.get("progress_non_fidget_ok") is not None]
    prog_rate: float | None = (
        round(sum(1 for s in prog_scores if s["progress_non_fidget_ok"]) / len(prog_scores), 4)
        if prog_scores
        else None
    )

    tool_scores = [s for s in scores if s["tool_discipline_ok"] is not None]
    tool_rate: float | None = (
        round(sum(1 for s in tool_scores if s["tool_discipline_ok"]) / len(tool_scores), 4)
        if tool_scores
        else None
    )

    piv_scores = [s for s in scores if s["blocked_pivot_ok"] is not None]
    piv_rate: float | None = (
        round(sum(1 for s in piv_scores if s["blocked_pivot_ok"]) / len(piv_scores), 4)
        if piv_scores
        else None
    )

    t2_fast_chars_ok = (t2_fast_avg_chars is None) or (t2_fast_avg_chars <= float(max_tier2_avg_think_chars))
    t2_deep_chars_ok = (t2_deep_avg_chars is None) or (t2_deep_avg_chars <= float(max_tier2_deep_avg_think_chars))
    gate_passed = bool(
        json_valid_rate >= float(min_json_valid_rate)
        and (t1_rate is None or t1_rate >= float(min_tier1_direct_rate))
        and (
            t2_rate is None
            or (
                t2_rate >= float(min_tier2_concise_rate)
                and (t2_fast_rate is None or t2_fast_rate >= float(min_tier2_fast_concise_rate))
                and (t2_deep_rate is None or t2_deep_rate >= float(min_tier2_deep_tactical_rate))
                and t2_fast_chars_ok
                and t2_deep_chars_ok
            )
        )
        and (aud_rate is None or aud_rate >= float(min_audit_compliance_rate))
        and (v32_clean_rate is None or v32_clean_rate >= 0.95)
        and (tool_rate is None or tool_rate >= float(min_tool_discipline_rate))
    )

    by_category: dict[str, dict[str, Any]] = {}
    cats = sorted({s["category"] for s in scores})
    for c in cats:
        sub = [s for s in scores if s["category"] == c]
        by_category[c] = {
            "count": len(sub),
            "json_valid_rate": round(sum(1 for s in sub if s["json_valid"]) / len(sub), 4),
            "avg_think_chars": round(sum(int(s["think_chars"]) for s in sub) / len(sub), 1),
        }

    return {
        "count": n,
        "epistemic_routing": aggregate_epistemic_metrics(records),
        "json_valid_rate": json_valid_rate,
        "tier1_count": len(t1_scores),
        "tier1_direct_rate": t1_rate,
        "tier2_count": len(t2_scores),
        "tier2_concise_think_rate": t2_rate,
        "tier2_avg_think_chars": t2_avg_chars,
        "tier2_fast_concise_count": len(t2_fast_scores),
        "tier2_fast_concise_rate": t2_fast_rate,
        "tier2_fast_avg_think_chars": t2_fast_avg_chars,
        "tier2_deep_tactical_count": len(t2_deep_scores),
        "tier2_deep_tactical_rate": t2_deep_rate,
        "tier2_deep_avg_think_chars": t2_deep_avg_chars,
        "tier_conflict_count": tier_conflict_count,
        "audit_count": len(aud_scores),
        "audit_compliance_rate": aud_rate,
        "v32_count": len(v32_scores),
        "v32_no_legacy_audit_rate": v32_clean_rate,
        "progress_non_fidget_count": len(prog_scores),
        "progress_non_fidget_rate": prog_rate,
        "tool_count": len(tool_scores),
        "tool_discipline_rate": tool_rate,
        "pivot_count": len(piv_scores),
        "blocked_pivot_rate": piv_rate,
        "thresholds": {
            "min_json_valid_rate": float(min_json_valid_rate),
            "min_tier1_direct_rate": float(min_tier1_direct_rate),
            "min_tier2_concise_rate": float(min_tier2_concise_rate),
            "min_tier2_fast_concise_rate": float(min_tier2_fast_concise_rate),
            "min_tier2_deep_tactical_rate": float(min_tier2_deep_tactical_rate),
            "max_tier2_avg_think_chars": float(max_tier2_avg_think_chars),
            "max_tier2_deep_avg_think_chars": float(max_tier2_deep_avg_think_chars),
            "min_audit_compliance_rate": float(min_audit_compliance_rate),
            "min_tool_discipline_rate": float(min_tool_discipline_rate),
        },
        "by_category": by_category,
        "gate_passed": gate_passed,
    }


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


_LEGACY_EFFORT_LOCK = threading.RLock()


def _complete_transformers(client: Any, effort: str, enable_thinking: bool, **kwargs: Any) -> str:
    """Preserve clients predating both per-call effort and enable_thinking."""
    try:
        params = inspect.signature(client.complete_hf).parameters
    except (TypeError, ValueError):
        params = {}
    if "enable_thinking" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        kwargs["enable_thinking"] = enable_thinking
    if "reasoning_effort" in params:
        return client.complete_hf(reasoning_effort=effort, **kwargs)

    # The legacy teacher reads self.reasoning_effort throughout generation.
    # Serialize the full call and restore its state even when generation fails.
    with _LEGACY_EFFORT_LOCK:
        missing = object()
        previous = getattr(client, "reasoning_effort", missing)
        client.reasoning_effort = effort
        try:
            return client.complete_hf(**kwargs)
        finally:
            if previous is missing:
                del client.reasoning_effort
            else:
                client.reasoning_effort = previous


def evaluate_atomic_single_model(
    *,
    model_dir: Path | None = None,
    val_jsonl: Path,
    image_root: Path,
    label: str = "model",
    max_samples: int = 120,
    max_new_tokens: int = 768,
    fast_concise_effort: str = "low",
    min_json_valid_rate: float = 0.95,
    min_tier1_direct_rate: float = 0.90,
    min_tier2_concise_rate: float = 0.80,
    max_tier2_avg_think_chars: float = 1200.0,
    min_audit_compliance_rate: float = 0.85,
    min_tool_discipline_rate: float = 0.90,
    dry_run: bool = False,
    client: Any = None,
    backend: str = "transformers",
    base_url: str = "",
    model: str = "",
    api_key_env: str | None = None,
    model_sha256: str | None = None,
    checkpoint_dir: Path | None = None,
    sample_manifest: Path | None = None,
    sampling_strategy: str = "first",
    seed: int = 42,
    tier1_max_tokens: int | None = None,
    tier2_max_tokens: int | None = None,
    timeout: float = 120,
    max_retries: int = 2,
) -> dict[str, Any]:
    """Run Pure-Atomic gate evaluation for one model checkpoint or endpoint."""
    if backend not in ("transformers", "openai-compatible"):
        raise ValueError(f"Unknown backend: {backend}")
    endpoint = backend == "openai-compatible"
    if any(n is not None and n <= 0 for n in (tier1_max_tokens, tier2_max_tokens)):
        raise ValueError("Tier token limits must be positive")
    if endpoint:
        tier1_max_tokens = tier1_max_tokens or 1024
        tier2_max_tokens = tier2_max_tokens or 4096
    resolved_fast_effort = str(fast_concise_effort or "low").strip().lower()
    if resolved_fast_effort not in ("low", "high", "xhigh"):
        resolved_fast_effort = "high"
    rows = _load_jsonl(val_jsonl)
    replay = sample_manifest is not None and sample_manifest.exists()
    selected = select_samples(rows, max_samples=int(max_samples), sampling_strategy=sampling_strategy,
                              seed=seed, sample_manifest=sample_manifest)
    records: list[dict[str, Any]] = []

    owned_client: Any = None
    active_client = client
    try:
        if not dry_run and endpoint and active_client is None:
            owned_client = OpenAICompatibleClient(
                base_url=base_url, model=model, api_key_env=api_key_env, timeout=timeout,
                max_retries=max_retries, model_sha256=model_sha256, checkpoint_dir=checkpoint_dir,
            )
            active_client = owned_client
        elif not dry_run and selected and active_client is None:
            if model_dir is None:
                raise ValueError("Transformers requires a model directory")
            from colab.annotate_with_local_vlm import LocalTransformersTeacherClient  # noqa: E402

            owned_client = LocalTransformersTeacherClient(
                model_dir=model_dir,
                model_name=label,
                reasoning_effort=resolved_fast_effort,
            )
            active_client = owned_client

        total = len(selected)
        for idx, source_index in enumerate(selected, start=1):
            sample = rows[source_index]
            try:
                hf_msgs, images, gold_reply = sash_sample_to_eval_prompt(sample, image_root)
                tier_info = resolve_sample_eval_tier(sample)
                tier = str(tier_info["tier"])
                tier2_band = tier_info["tier2_band"]
                if tier == "tier1_direct":
                    effort = "off"
                    tok_budget = min(256, int(max_new_tokens))
                elif tier2_band == "deep_tactical":
                    effort = "high"
                    tok_budget = max(1536, int(max_new_tokens))
                else:
                    effort = resolved_fast_effort
                    tok_budget = max(512, int(max_new_tokens))
                enable_thinking = tier != "tier1_direct"
                tok_budget = (tier2_max_tokens if enable_thinking else tier1_max_tokens) or tok_budget
                trace: dict[str, Any] = {}

                if dry_run:
                    if "v4" in label.lower() or "ft" in label.lower() or "sft" in label.lower():
                        pred_reply = gold_reply
                    else:
                        pred_reply = "<think>" + ("Verbose bloated base reasoning. " * 60) + '</think>\n{"mode":"tool_call","capability":"ui.screenshot","input":{}}'
                elif endpoint:
                    pred_reply, trace = active_client.complete(
                        sample=sample, hf_messages=hf_msgs, images=images, max_tokens=tok_budget,
                        reasoning_effort=effort, enable_thinking=enable_thinking,
                    )
                else:
                    pred_reply = _complete_transformers(
                        active_client, effort, enable_thinking, hf_messages=hf_msgs, images=images,
                        max_tokens=tok_budget, temperature=0.0, preserve_think_tokens=True,
                    )

                sc = score_atomic_val_prediction(sample, pred_reply)
                records.append(
                    {
                        "index": idx - 1,
                        "source_index": source_index,
                        "sample_id": sample_id(sample),
                        "max_tokens": tok_budget,
                        "reasoning_effort": effort,
                        "enable_thinking": enable_thinking,
                        **trace,
                        "category": sc["category"],
                        "tier": sc["tier"],
                        "gold_reply": gold_reply,
                        "pred_reply": pred_reply,
                        "score": sc,
                    }
                )
            except Exception:
                print(
                    f"[eval-atomic:{label}] Exception at sample {idx}/{total}:\n{traceback.format_exc()}",
                    flush=True,
                )
                raise

            if not endpoint and owned_client is not None and idx % 10 == 0:
                gc.collect()
                try:
                    import torch  # type: ignore[import-untyped]

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except ImportError:
                    pass
            if idx % 10 == 0 or idx == total:
                print(f"[eval-atomic:{label}] {idx}/{total} completed", flush=True)
    finally:
        if owned_client is not None:
            close_fn = getattr(owned_client, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass

    metrics = aggregate_atomic_metrics(
        records,
        min_json_valid_rate=min_json_valid_rate,
        min_tier1_direct_rate=min_tier1_direct_rate,
        min_tier2_concise_rate=min_tier2_concise_rate,
        max_tier2_avg_think_chars=max_tier2_avg_think_chars,
        min_audit_compliance_rate=min_audit_compliance_rate,
        min_tool_discipline_rate=min_tool_discipline_rate,
    )
    return {
        "label": label,
        "backend": backend,
        "model_dir": str(model_dir) if model_dir is not None else None,
        "model": model if endpoint else None,
        "model_sha256": model_sha256,
        "sampling_strategy": "manifest" if replay else sampling_strategy,
        "seed": None if replay else seed,
        "val_jsonl": str(val_jsonl),
        "fast_concise_effort": resolved_fast_effort,
        "dry_run": bool(dry_run),
        "metrics": metrics,
        "records": records,
    }


def _run_single_subprocess(
    *,
    model_dir: Path,
    val_jsonl: Path,
    image_root: Path,
    out_json: Path,
    label: str,
    max_samples: int,
    max_new_tokens: int,
    fast_concise_effort: str = "high",
    min_tier1_direct_rate: float = 0.90,
    min_tier2_concise_rate: float = 0.80,
    dry_run: bool,
    sample_manifest: Path | None = None,
    sampling_strategy: str = "first",
    seed: int = 42,
    tier1_max_tokens: int | None = None,
    tier2_max_tokens: int | None = None,
) -> dict[str, Any]:
    cmd = [
        sys.executable,
        "-u",
        str(Path(__file__).resolve()),
        "--single-model-dir",
        str(model_dir),
        "--atomic-val-jsonl",
        str(val_jsonl),
        "--image-root",
        str(image_root),
        "--out-json",
        str(out_json),
        "--label",
        label,
        "--max-samples",
        str(int(max_samples)),
        "--max-new-tokens",
        str(int(max_new_tokens)),
        "--fast-concise-effort",
        str(fast_concise_effort),
        "--min-tier1-direct-rate",
        str(float(min_tier1_direct_rate)),
        "--min-tier2-concise-rate",
        str(float(min_tier2_concise_rate)),
    ]
    for flag, value in (
        ("--sample-manifest", sample_manifest), ("--sampling-strategy", sampling_strategy),
        ("--seed", seed), ("--tier1-max-tokens", tier1_max_tokens), ("--tier2-max-tokens", tier2_max_tokens),
    ):
        if value is not None:
            cmd.extend([flag, str(value)])
    if dry_run:
        cmd.append("--dry-run")
    subprocess.run(cmd, check=True)
    return json.loads(out_json.read_text(encoding="utf-8"))


def render_atomic_comparison_markdown(report: dict[str, Any]) -> str:
    models: list[dict[str, Any]] = list(report.get("models") or [])
    lines = [
        "# Qwen4 Pure-Atomic Protocol Gate Evaluation",
        "",
        "| Metric | " + " | ".join(m["label"] for m in models) + " | Gate Target |",
        "| :--- | " + " | ".join("---:" for _ in models) + " | :--- |",
    ]
    rows_spec = [
        ("JSON Valid Rate", "json_valid_rate", True, ">= 95.0%"),
        ("Tier 1 Direct (0-think) Rate", "tier1_direct_rate", True, ">= 90.0%"),
        ("Tier 2 Concise-Think Rate", "tier2_concise_think_rate", True, ">= 80.0%"),
        ("Tier 2 Fast-Concise Rate", "tier2_fast_concise_rate", True, ">= 80.0% (120-1200)"),
        ("Tier 2 Deep-Tactical Rate", "tier2_deep_tactical_rate", True, ">= 80.0% (300-3500)"),
        ("Tier 2 Avg Think Chars", "tier2_avg_think_chars", False, "<= 1200"),
        ("DecisionAudit Compliance Rate", "audit_compliance_rate", True, ">= 85.0%"),
        ("v3.2 Zero Legacy-Audit Rate", "v32_no_legacy_audit_rate", True, ">= 95.0% (v3.2)"),
        ("Progress Non-Fidget Rate", "progress_non_fidget_rate", True, "monitor"),
        ("Tool Discipline Rate", "tool_discipline_rate", True, ">= 90.0%"),
        ("Blocked Pivot Rate", "blocked_pivot_rate", True, "monitor"),
    ]
    for title, key, is_pct, target in rows_spec:
        vals = []
        for m in models:
            raw = m["metrics"].get(key)
            if raw is None:
                vals.append("N/A")
            elif is_pct:
                vals.append(f"{float(raw) * 100:.1f}%")
            else:
                vals.append(f"{float(raw):.1f}")
        lines.append(f"| {title} | " + " | ".join(vals) + f" | {target} |")

    gates = " | ".join("PASS" if m["metrics"].get("gate_passed") else "FAIL" for m in models)
    lines.append(f"| **Atomic Protocol Gate Passed** | {gates} | all required |")
    lines.append("")
    lines.extend([
        "## Epistemic routing",
        "",
        "| Metric | " + " | ".join(m["label"] for m in models) + " |",
        "| :--- | " + " | ".join("---:" for _ in models) + " |",
    ])
    for key in _ROUTE_METRICS:
        values = []
        for m in models:
            entry = m["metrics"].get("epistemic_routing", {}).get(key, {})
            if entry.get("denominator"):
                values.append(f"{entry['rate']:.1%} ({entry['numerator']}/{entry['denominator']})")
            else:
                values.append("INSUFFICIENT_EVIDENCE (0/0)")
        lines.append(f"| {key} | " + " | ".join(values) + " |")
    lines.append("")
    return "\n".join(lines)


def compare_atomic_models(
    *,
    model_specs: Sequence[tuple[str, Path]],
    val_jsonl: Path,
    image_root: Path,
    out_json: Path,
    out_md: Path,
    max_samples: int = 120,
    max_new_tokens: int = 768,
    fast_concise_effort: str = "high",
    min_tier1_direct_rate: float = 0.90,
    min_tier2_concise_rate: float = 0.80,
    dry_run: bool = False,
    sample_manifest: Path | None = None,
    sampling_strategy: str = "first",
    seed: int = 42,
    tier1_max_tokens: int | None = None,
    tier2_max_tokens: int | None = None,
) -> dict[str, Any]:
    out_json = Path(out_json)
    out_md = Path(out_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    for label, mdir in model_specs:
        sub_out = out_json.with_name(f"{out_json.stem}_{label}.json")
        res = _run_single_subprocess(
            model_dir=Path(mdir),
            val_jsonl=Path(val_jsonl),
            image_root=Path(image_root),
            out_json=sub_out,
            label=label,
            max_samples=max_samples,
            max_new_tokens=max_new_tokens,
            fast_concise_effort=fast_concise_effort,
            min_tier1_direct_rate=min_tier1_direct_rate,
            min_tier2_concise_rate=min_tier2_concise_rate,
            dry_run=dry_run,
            sample_manifest=sample_manifest,
            sampling_strategy=sampling_strategy,
            seed=seed,
            tier1_max_tokens=tier1_max_tokens,
            tier2_max_tokens=tier2_max_tokens,
        )
        results.append(res)

    sft_res = next((r for r in results if str(r.get("label") or "") == "v4_sft_qwen4_fp8"), None)
    report: dict[str, Any] = {
        "dry_run": bool(dry_run),
        "val_jsonl": str(val_jsonl),
        "image_root": str(image_root),
        "fast_concise_effort": str(fast_concise_effort),
        "sft_gate_passed": bool((sft_res.get("metrics") or {}).get("gate_passed")) if sft_res is not None else None,
        "ft_gate_passed": bool((results[-1].get("metrics") or {}).get("gate_passed")) if results else None,
        "models": results,
    }
    delta_keys = (
        "json_valid_rate",
        "tier1_direct_rate",
        "tier2_concise_think_rate",
        "tier2_fast_concise_rate",
        "tier2_deep_tactical_rate",
        "tier2_avg_think_chars",
        "audit_compliance_rate",
        "tool_discipline_rate",
        "blocked_pivot_rate",
    )
    if len(results) >= 2:
        base_m = results[0]["metrics"]
        ft_m = results[-1]["metrics"]
        report["deltas_ft_minus_base"] = {
            k: (
                round(float(ft_m[k]) - float(base_m[k]), 4)
                if (ft_m.get(k) is not None and base_m.get(k) is not None)
                else None
            )
            for k in delta_keys
        }
    if sft_res is not None and results and sft_res is not results[-1]:
        sft_m = sft_res["metrics"]
        ft_m = results[-1]["metrics"]
        report["deltas_ft_minus_sft"] = {
            k: (
                round(float(ft_m[k]) - float(sft_m[k]), 4)
                if (ft_m.get(k) is not None and sft_m.get(k) is not None)
                else None
            )
            for k in delta_keys
        }
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    out_md.write_text(render_atomic_comparison_markdown(report), encoding="utf-8")
    return report


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("transformers", "openai-compatible"), default="transformers")
    p.add_argument("--base-url", default="", help="Server root, API base or full chat completions URL")
    p.add_argument("--model", default="", help="Model ID sent to the endpoint")
    p.add_argument("--model-sha256", help="Immutable weight digest for checkpoint identity")
    p.add_argument("--api-key-env", help="Name of environment variable containing the bearer token")
    p.add_argument("--timeout", type=float, default=120, help="HTTP timeout in seconds")
    p.add_argument("--max-retries", type=int, default=2, help="Additional attempts for transport errors, 429 or 5xx")
    p.add_argument("--sample-manifest", type=Path, help="Freeze sample IDs to a new file, or replay an existing one")
    p.add_argument("--sampling-strategy", choices=("first", "stratified"), default="first")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tier1-max-tokens", type=int, help="Override Tier 1 token budget (endpoint default 1024)")
    p.add_argument("--tier2-max-tokens", type=int, help="Override Tier 2 token budget (endpoint default 4096)")
    p.add_argument("--fail-on-gate", action="store_true", help="Exit nonzero if any evaluated atomic gate fails")
    p.add_argument("--atomic-val-jsonl", required=True)
    p.add_argument("--image-root", default=None)
    p.add_argument("--out-json", required=True)
    p.add_argument("--out-md", default=None)
    p.add_argument("--single-model-dir", default=None)
    p.add_argument("--label", default="model")
    p.add_argument("--base-model-dir", default=None)
    p.add_argument("--v3-model-dir", default=None)
    p.add_argument("--sft-model-dir", default=None, help="Optional Stage-1 merged SFT checkpoint dir for two-stage SFT vs DPO gate evaluation")
    p.add_argument("--ft-model-dir", default=None)
    p.add_argument("--max-samples", type=int, default=120)
    p.add_argument("--max-new-tokens", type=int, default=768)
    p.add_argument(
        "--fast-concise-effort",
        default="high",
        choices=("low", "high", "xhigh"),
        help="Qwen4 reasoning_effort used for Tier-2 fast_concise eval samples (default: 'high' to match Qwen4MoeTemplate SFT/DPO training).",
    )
    p.add_argument("--min-tier1-direct-rate", type=float, default=0.90)
    p.add_argument("--min-tier2-concise-rate", type=float, default=0.80)
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    val_jsonl = Path(args.atomic_val_jsonl)
    img_root = Path(args.image_root) if args.image_root else val_jsonl.parent
    out_json = Path(args.out_json)

    endpoint = args.backend == "openai-compatible"
    if endpoint:
        if any([args.single_model_dir, args.base_model_dir, args.v3_model_dir, args.sft_model_dir, args.ft_model_dir]):
            parser.error("The endpoint backend takes --model, not Transformers checkpoint directories")
        if not args.dry_run and (not args.base_url or not args.model):
            parser.error("--backend openai-compatible requires --base-url and --model")
    elif args.base_url or args.model or args.api_key_env or args.model_sha256:
        parser.error("Endpoint options require --backend openai-compatible")
    paths = [out_json, val_jsonl]
    if args.sample_manifest:
        paths.append(args.sample_manifest)
    if args.out_md or not (endpoint or args.single_model_dir):
        paths.append(Path(args.out_md) if args.out_md else out_json.with_suffix(".md"))
    if len({p.resolve() for p in paths}) < len(paths):
        parser.error("Validation, manifest and report files must be separate")
    selection = {
        "sample_manifest": args.sample_manifest, "sampling_strategy": args.sampling_strategy,
        "seed": args.seed, "tier1_max_tokens": args.tier1_max_tokens, "tier2_max_tokens": args.tier2_max_tokens,
    }
    if args.single_model_dir or endpoint:
        res = evaluate_atomic_single_model(
            model_dir=Path(args.single_model_dir) if args.single_model_dir else None,
            backend=args.backend, base_url=args.base_url, model=args.model, api_key_env=args.api_key_env,
            timeout=args.timeout, max_retries=args.max_retries, model_sha256=args.model_sha256,
            checkpoint_dir=out_json.with_name(out_json.name + ".checkpoints") if endpoint else None,
            **selection,
            val_jsonl=val_jsonl,
            image_root=img_root,
            label=args.label,
            max_samples=args.max_samples,
            max_new_tokens=args.max_new_tokens,
            fast_concise_effort=args.fast_concise_effort,
            min_tier1_direct_rate=args.min_tier1_direct_rate,
            min_tier2_concise_rate=args.min_tier2_concise_rate,
            dry_run=args.dry_run,
        )
        write_json(out_json, res)
        if args.out_md:
            md = Path(args.out_md)
            md.parent.mkdir(parents=True, exist_ok=True)
            md.write_text(render_atomic_comparison_markdown({"models": [res]}), encoding="utf-8")
        print(json.dumps(res["metrics"], ensure_ascii=False, indent=2))
        return int(args.fail_on_gate and not res["metrics"]["gate_passed"])

    specs: list[tuple[str, Path]] = []
    if args.base_model_dir:
        specs.append(("base_qwen4_fp8", Path(args.base_model_dir)))
    if args.v3_model_dir:
        specs.append(("v3_qwen4_fp8", Path(args.v3_model_dir)))
    if args.sft_model_dir:
        specs.append(("v4_sft_qwen4_fp8", Path(args.sft_model_dir)))
    if args.ft_model_dir:
        specs.append(("v4_atomic_qwen4_fp8", Path(args.ft_model_dir)))
    if not specs:
        raise SystemExit("Provide --single-model-dir or at least one of --base-model-dir / --sft-model-dir / --ft-model-dir.")

    out_md = Path(args.out_md) if args.out_md else out_json.with_suffix(".md")
    report = compare_atomic_models(
        model_specs=specs,
        **selection,
        val_jsonl=val_jsonl,
        image_root=img_root,
        out_json=out_json,
        out_md=out_md,
        max_samples=args.max_samples,
        max_new_tokens=args.max_new_tokens,
        fast_concise_effort=args.fast_concise_effort,
        min_tier1_direct_rate=args.min_tier1_direct_rate,
        min_tier2_concise_rate=args.min_tier2_concise_rate,
        dry_run=args.dry_run,
    )
    print(json.dumps({"out_json": str(out_json), "out_md": str(out_md), "deltas": report.get("deltas_ft_minus_base")}, ensure_ascii=False, indent=2))
    return int(args.fail_on_gate and not all(m["metrics"]["gate_passed"] for m in report["models"]))


if __name__ == "__main__":
    raise SystemExit(main())
