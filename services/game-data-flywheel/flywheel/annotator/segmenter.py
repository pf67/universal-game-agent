"""Keyframe / Adaptive-Thinking step classifier for episodes."""

from __future__ import annotations

from typing import Any

from flywheel.action_dsl import validate_action_dsl


def _modality(action_dsl: str) -> str:
    try:
        parsed = validate_action_dsl(action_dsl)
        if parsed.kind == "drag":
            return "drag"
        if parsed.is_mouse:
            return "mouse"
        if parsed.is_keyboard:
            return "keyboard"
        return parsed.kind
    except ValueError:
        return "unknown"


def classify_episode_steps(
    events: list[dict[str, Any]],
    *,
    force_think_interval: int = 12,
    think_diff_threshold: float = 0.06,
    stuck_diff_threshold: float = 0.008,
) -> list[str]:
    """Assign 'think' or 'instant' to each event in chronological order."""
    modes: list[str] = []
    steps_since_think = 0
    stuck_streak = 0
    prev_modality: str | None = None
    prev_action: str | None = None

    for idx, ev in enumerate(events):
        diff = float(ev.get("screen_diff", 0.0))
        action = str(ev.get("action_dsl", ""))
        mod = _modality(action)

        already_think = ev.get("step_mode") == "think"
        is_first = idx == 0
        major_scene_shift = diff >= think_diff_threshold
        modality_switched = prev_modality is not None and mod != prev_modality
        was_stuck_or_breakout = stuck_streak >= 2 and (action != prev_action or diff >= 0.02)
        forced_periodic = steps_since_think >= force_think_interval

        if (
            already_think
            or is_first
            or major_scene_shift
            or modality_switched
            or was_stuck_or_breakout
            or forced_periodic
        ):
            modes.append("think")
            steps_since_think = 0
        else:
            modes.append("instant")
            steps_since_think += 1

        if diff < stuck_diff_threshold:
            stuck_streak += 1
        else:
            stuck_streak = 0
        prev_modality = mod
        prev_action = action

    return modes
