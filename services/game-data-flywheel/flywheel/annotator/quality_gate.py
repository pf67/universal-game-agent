"""Deterministic quality gate, dead-loop filter, and optional LAN GroundingDINO check."""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from flywheel.action_dsl import validate_action_dsl
from flywheel.image_utils import is_frame_healthy


@dataclass
class QualityDecision:
    """Per-event verification result."""

    event_id: int
    seq: int
    status: str  # 'pass' | 'warn' | 'reject'
    reasons: list[str] = field(default_factory=list)


def _check_dino_health(dino_url: str) -> bool:
    try:
        with httpx.Client(timeout=1.5) as client:
            r = client.get(f"{dino_url.rstrip('/')}/health")
        return r.status_code == 200
    except Exception:  # noqa: BLE001
        return False


def _query_dino_boxes(
    dino_url: str,
    image_path: Path,
    prompt: str = "button . card . icon . character . option .",
) -> list[list[float]]:
    """Query LAN GroundingDINO and return normalized [x1,y1,x2,y2] boxes in [0, 1000]."""
    try:
        b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
        payload = {
            "prompt": prompt,
            "image": b64,
            "box_threshold": 0.30,
            "text_threshold": 0.25,
            "variant": "tiny",
            "max_detections": 20,
        }
        with httpx.Client(timeout=8.0) as client:
            resp = client.post(f"{dino_url.rstrip('/')}/dino/predict", json=payload)
        resp.raise_for_status()
        data = resp.json()
        boxes: list[list[float]] = []
        for det in data.get("detections", []):
            bn = det.get("box_normalized")
            if isinstance(bn, list) and len(bn) == 4:
                boxes.append([max(0.0, min(1000.0, float(v) * 1000.0)) for v in bn])
        return boxes
    except Exception:  # noqa: BLE001
        return []


def evaluate_episode_quality(
    *,
    episode: dict[str, Any],
    events: list[dict[str, Any]],
    dino_url: str | None = None,
    max_dino_samples: int = 3,
) -> list[QualityDecision]:
    """Run deterministic and teacher-based quality checks across all events in an episode."""
    raw_dir = Path(episode["raw_dir"])
    dino_available = bool(dino_url) and _check_dino_health(dino_url or "")
    dino_checks_used = 0

    # Precompute dead-loop indices (>= 6 identical consecutive actions with diff < 0.005).
    dead_loop_seqs: set[int] = set()
    recovery_seqs: set[int] = set()
    run_start = 0
    for idx in range(len(events) + 1):
        same_as_prev = (
            0 < idx < len(events)
            and events[idx]["action_dsl"] == events[idx - 1]["action_dsl"]
            and float(events[idx].get("screen_diff", 0.0)) < 0.005
            and float(events[idx - 1].get("screen_diff", 0.0)) < 0.005
        )
        if not same_as_prev:
            run_len = idx - run_start
            if run_len >= 6:
                for k in range(run_start, idx):
                    dead_loop_seqs.add(int(events[k]["seq"]))
                if idx < len(events) and float(events[idx].get("screen_diff", 0.0)) >= 0.02:
                    recovery_seqs.add(int(events[idx]["seq"]))
            run_start = idx

    decisions: list[QualityDecision] = []
    for ev in events:
        ev_id = int(ev["id"])
        seq = int(ev["seq"])
        reasons: list[str] = []
        status = "pass"

        # 1. Action DSL validation
        parsed = None
        try:
            parsed = validate_action_dsl(str(ev["action_dsl"]))
        except ValueError as exc:
            decisions.append(QualityDecision(ev_id, seq, "reject", [f"invalid_action:{exc}"]))
            continue

        # 2. Frame health check (including optional frame_mid triplet)
        ok_b, msg_b = is_frame_healthy(raw_dir / str(ev["frame_before"]))
        ok_a, msg_a = is_frame_healthy(raw_dir / str(ev["frame_after"]))
        ok_m, msg_m = True, "none"
        if ev.get("frame_mid"):
            ok_m, msg_m = is_frame_healthy(raw_dir / str(ev["frame_mid"]))
        if not ok_b or not ok_a or not ok_m:
            decisions.append(
                QualityDecision(ev_id, seq, "reject", [f"corrupt_frame:b={msg_b},m={msg_m},a={msg_a}"])
            )
            continue

        # 3. Dead-loop filter
        if seq in dead_loop_seqs:
            decisions.append(QualityDecision(ev_id, seq, "reject", ["dead_loop"]))
            continue
        if seq in recovery_seqs:
            reasons.append("recovery_breakout")

        # 4. Teacher verification checks for think steps & weak clicks
        try:
            tags = json.loads(ev.get("tags_json") or "[]")
        except json.JSONDecodeError:
            tags = []

        step_mode = str(ev.get("step_mode") or "instant")
        conf = ev.get("confidence")
        if "teacher_unreasonable" in tags:
            status = "reject"
            reasons.append("teacher_unreasonable")
        elif step_mode == "think":
            if not ev.get("thought_text"):
                status = "warn"
                reasons.append("missing_thought")
            elif conf is not None:
                c_val = float(conf)
                if c_val < 0.40:
                    status = "reject"
                    reasons.append(f"low_confidence({c_val:.2f})")
                elif c_val < 0.60:
                    status = "warn"
                    reasons.append(f"borderline_confidence({c_val:.2f})")

        if status != "reject" and "weak_inferred_drag" in tags and conf is None:
            status = "warn"
            reasons.append("unverified_weak_drag")
        if status != "reject" and "weak_inferred_click" in tags and conf is None:
            status = "warn"
            reasons.append("unverified_weak_click")
        if status == "pass" and "spoiler_sanitized" in tags:
            status = "warn"
            reasons.append("spoiler_sanitized")

        # 5. Optional advisory GroundingDINO cross-check for clicks
        if (
            dino_available
            and dino_checks_used < max_dino_samples
            and parsed.kind in ("click", "rclick", "mclick")
            and parsed.primary_point is not None
        ):
            dino_checks_used += 1
            boxes = _query_dino_boxes(dino_url or "", raw_dir / str(ev["frame_before"]))
            if boxes:
                px, py = parsed.primary_point
                matched = any(
                    (b[0] - 20 <= px <= b[2] + 20) and (b[1] - 20 <= py <= b[3] + 20)
                    for b in boxes
                )
                reasons.append("dino_box_match" if matched else "dino_no_box")

        if not reasons:
            reasons.append("ok")
        decisions.append(QualityDecision(ev_id, seq, status, reasons))

    return decisions
