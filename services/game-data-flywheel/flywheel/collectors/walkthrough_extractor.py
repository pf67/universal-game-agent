"""Channel 3b (v1 + v2): Weakly-supervised transition & inverse-dynamics drag extractor for walkthrough videos."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable, Sequence

import av
import cv2
import numpy as np

from flywheel.action_dsl import (
    format_click_action,
    format_drag_action,
    format_wait_action,
)
from flywheel.collectors.bilibili_harvester import (
    ViewMode,
    load_video_provenance_manifest,
)
from flywheel.collectors.video_scene_gate import (
    apply_spectator_mask,
    filter_gameplay_frames,
    save_mask_comparison,
)
from flywheel.config import FlywheelConfig, Genre, VALID_GENRES
from flywheel.db import FlywheelDB
from flywheel.image_utils import compute_screen_diff, detect_change_bbox, resize_and_save_jpeg


def _sample_video_frames(video_path: Path, sample_fps: float = 2.0) -> list[tuple[int, np.ndarray]]:
    """Decode video frames sampled cleanly at `sample_fps` using PyAV."""
    sampled: list[tuple[int, np.ndarray]] = []
    step_ms = max(40, int(round(1000.0 / max(0.25, float(sample_fps)))))
    next_ms = 0

    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        tb = float(stream.time_base) if stream.time_base else (1.0 / 1000.0)
        fallback_ms = 0
        for frame in container.decode(video=0):
            pts = frame.pts if frame.pts is not None else frame.dts
            cur_ms = int(round(pts * tb * 1000.0)) if pts is not None else fallback_ms
            fallback_ms += 33
            if cur_ms >= next_ms:
                sampled.append((cur_ms, frame.to_ndarray(format="rgb24")))
                next_ms = cur_ms + step_ms
    return sampled


def _roi_slice(arr: np.ndarray, x1: float, y1: float, x2: float, y2: float) -> tuple[np.ndarray, int, int]:
    h, w = arr.shape[:2]
    px1 = max(0, min(w, int(round(x1 * w))))
    py1 = max(0, min(h, int(round(y1 * h))))
    px2 = max(px1 + 1, min(w, int(round(x2 * w))))
    py2 = max(py1 + 1, min(h, int(round(y2 * h))))
    return arr[py1:py2, px1:px2], px1, py1


def _roi_diff_and_centroid(
    arr_a: np.ndarray,
    arr_b: np.ndarray,
    box: tuple[float, float, float, float],
    *,
    pixel_threshold: int = 24,
) -> tuple[float, tuple[int, int] | None]:
    """Compute changed pixel ratio inside normalized ROI `box` and global `[0..1000]` centroid."""
    h, w = arr_a.shape[:2]
    roi_a, ox, oy = _roi_slice(arr_a, *box)
    roi_b, _, _ = _roi_slice(arr_b, *box)
    if roi_a.size == 0 or roi_b.size == 0:
        return 0.0, None
    if roi_a.shape != roi_b.shape:
        roi_b = cv2.resize(roi_b, (roi_a.shape[1], roi_a.shape[0]), interpolation=cv2.INTER_AREA)
    ga = cv2.cvtColor(roi_a, cv2.COLOR_RGB2GRAY)
    gb = cv2.cvtColor(roi_b, cv2.COLOR_RGB2GRAY)
    diff = cv2.absdiff(ga, gb)
    mask = (diff >= pixel_threshold).astype(np.uint8) * 255
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    changed = int(np.count_nonzero(mask))
    total = int(mask.shape[0] * mask.shape[1])
    ratio = changed / float(max(1, total))
    if changed == 0:
        return 0.0, None
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return ratio, None
    largest = max(contours, key=cv2.contourArea)
    moments = cv2.moments(largest)
    if moments["m00"] > 0:
        lx = moments["m10"] / moments["m00"]
        ly = moments["m01"] / moments["m00"]
    else:
        rx, ry, rw, rh = cv2.boundingRect(largest)
        lx, ly = rx + rw / 2.0, ry + rh / 2.0
    gx = max(0, min(1000, int(round(((ox + lx) / float(w)) * 1000.0))))
    gy = max(0, min(1000, int(round(((oy + ly) / float(h)) * 1000.0))))
    return round(ratio, 6), (gx, gy)


def _detect_color_mask_centroid(
    arr: np.ndarray,
    box: tuple[float, float, float, float],
    *,
    hsv_ranges: Sequence[tuple[tuple[int, int, int], tuple[int, int, int]]],
    min_pixels: int = 12,
) -> tuple[float, tuple[int, int] | None]:
    """Compute color-mask coverage ratio inside `box` and global `[0..1000]` centroid of largest blob."""
    h, w = arr.shape[:2]
    roi, ox, oy = _roi_slice(arr, *box)
    if roi.size == 0:
        return 0.0, None
    hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
    combined = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lo, hi in hsv_ranges:
        part = cv2.inRange(hsv, np.array(lo, dtype=np.uint8), np.array(hi, dtype=np.uint8))
        combined = cv2.bitwise_or(combined, part)
    count = int(np.count_nonzero(combined))
    ratio = count / float(max(1, combined.size))
    if count < min_pixels:
        return round(ratio, 6), None
    contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return round(ratio, 6), None
    largest = max(contours, key=cv2.contourArea)
    moments = cv2.moments(largest)
    if moments["m00"] > 0:
        lx = moments["m10"] / moments["m00"]
        ly = moments["m01"] / moments["m00"]
    else:
        rx, ry, rw, rh = cv2.boundingRect(largest)
        lx, ly = rx + rw / 2.0, ry + rh / 2.0
    gx = max(0, min(1000, int(round(((ox + lx) / float(w)) * 1000.0))))
    gy = max(0, min(1000, int(round(((oy + ly) / float(h)) * 1000.0))))
    return round(ratio, 6), (gx, gy)


def _snap_cardinal_direction(
    origin: tuple[int, int],
    hint_pt: tuple[int, int] | None,
    *,
    radius: int = 135,
) -> tuple[int, int]:
    """Snap a directional swipe from `origin` toward `hint_pt` onto a crisp cardinal axis (U/D/L/R)."""
    ox, oy = origin
    if hint_pt is None:
        return max(0, min(1000, ox - radius)), oy
    dx = hint_pt[0] - ox
    dy = hint_pt[1] - oy
    if abs(dx) < 8 and abs(dy) < 8:
        return max(0, min(1000, ox - radius)), oy
    if abs(dx) >= abs(dy):
        tx = ox + (radius if dx > 0 else -radius)
        ty = oy
    else:
        tx = ox
        ty = oy + (radius if dy > 0 else -radius)
    return max(0, min(1000, tx)), max(0, min(1000, ty))


def _extract_strategy_v2_interventions(
    samples: Sequence[tuple[int, np.ndarray]],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Channel 3b v2 inverse-dynamics extractor for real-time grid tactics (Arknights-style).

    Filters out 2x auto-combat enemy movement & combat explosions; fires only on real player
    bullet-time overlays (green deployable grid, 4-way facing wheel / red cancel X, operator card
    panel darkening, or bottom operator dock removal) and recovers two-phase `ACT drag` pairs:
      1. `arknights_deploy_drag`: bottom operator dock -> target battlefield tile (with green grid `frame_mid`).
      2. `arknights_direction_drag`: target tile center -> cardinal facing vector (with 4-way wheel `frame_mid`).
      3. `arknights_skill_click`: bullet-time operator panel click without dock deployment.
    """
    n = len(samples)
    gating = {
        "frames_analyzed": n,
        "intervention_windows": 0,
        "dropped_auto_combat_fx": 0,
        "emitted_drag": 0,
        "emitted_deploy_drag": 0,
        "emitted_direction_drag": 0,
        "emitted_click": 0,
    }
    if n < 3:
        return [], gating

    small_frames = [cv2.resize(arr, (320, 180), interpolation=cv2.INTER_AREA) for _, arr in samples]
    # Estimate clean battlefield left-panel baseline luma using median across clip.
    left_lumas = [
        float(np.mean(cv2.cvtColor(sf[22:135, 0:105], cv2.COLOR_RGB2GRAY)))
        for sf in small_frames
    ]
    baseline_left_luma = float(np.median(left_lumas))

    frame_signals: list[dict[str, Any]] = []
    for i, sf in enumerate(small_frames):
        # 1. Green deployable grid tiles on battlefield
        green_ratio, green_pt = _detect_color_mask_centroid(
            sf,
            (0.10, 0.12, 0.90, 0.80),
            hsv_ranges=[((42, 70, 58), (88, 255, 255))],
            min_pixels=45,
        )
        # 2. Orange striped attack-range preview / directional cone
        orange_ratio, orange_pt = _detect_color_mask_centroid(
            sf,
            (0.14, 0.12, 0.88, 0.82),
            hsv_ranges=[((8, 125, 135), (26, 255, 255))],
            min_pixels=20,
        )
        # 3. Red cancel `X` box next to the 4-way facing wheel
        red_cancel_ratio, red_cancel_pt = _detect_color_mask_centroid(
            sf,
            (0.20, 0.14, 0.84, 0.78),
            hsv_ranges=[((0, 140, 135), (8, 255, 255)), ((170, 140, 135), (180, 255, 255))],
            min_pixels=18,
        )
        # 4. Bright white rotated diamond edges inside battlefield
        bf_roi, _, _ = _roi_slice(sf, 0.22, 0.16, 0.82, 0.82)
        bf_hsv = cv2.cvtColor(bf_roi, cv2.COLOR_RGB2HSV)
        white_line_ratio = float(np.mean((bf_hsv[:, :, 1] <= 38) & (bf_hsv[:, :, 2] >= 205)))

        # 5. Bullet-time left operator info panel darkening (distinct from normal brighter left tiles)
        left_drop = baseline_left_luma - left_lumas[i]
        has_grid = green_ratio >= 0.018
        has_wheel = (red_cancel_ratio >= 0.0022 and left_drop >= 6.0) or (
            white_line_ratio >= 0.018 and orange_ratio >= 0.004 and left_drop >= 6.0
        ) or (red_cancel_ratio >= 0.0045 and white_line_ratio >= 0.012)
        has_panel_overlay = left_drop >= 14.0 and (orange_ratio >= 0.003 or white_line_ratio >= 0.012)

        is_intervention = bool(has_grid or has_wheel or has_panel_overlay)
        frame_signals.append(
            {
                "idx": i,
                "ts_ms": samples[i][0],
                "green_ratio": green_ratio,
                "green_pt": green_pt,
                "orange_ratio": orange_ratio,
                "orange_pt": orange_pt,
                "red_cancel_ratio": red_cancel_ratio,
                "red_cancel_pt": red_cancel_pt,
                "white_line_ratio": round(white_line_ratio, 5),
                "left_drop": round(left_drop, 2),
                "has_grid": has_grid,
                "has_wheel": has_wheel,
                "is_intervention": is_intervention,
            }
        )

    # Group contiguous intervention frames (bridging <= 1 gap frame / <= 350ms).
    raw_windows: list[tuple[int, int]] = []
    win_start: int | None = None
    last_active: int | None = None
    for i, sig in enumerate(frame_signals):
        if sig["is_intervention"]:
            if win_start is None:
                win_start = i
            last_active = i
        elif win_start is not None and last_active is not None:
            gap_ms = samples[i][0] - samples[last_active][0]
            if gap_ms > 350:
                raw_windows.append((win_start, last_active))
                win_start = None
                last_active = None
    if win_start is not None and last_active is not None:
        raw_windows.append((win_start, last_active))

    # Count gated-out auto-combat / particle motion frames outside intervention windows.
    in_window = [False] * n
    for ws, we in raw_windows:
        for k in range(max(0, ws - 1), min(n, we + 2)):
            in_window[k] = True
    for i in range(1, n):
        if not in_window[i]:
            d = compute_screen_diff(small_frames[i - 1], small_frames[i])
            if d >= 0.012:
                gating["dropped_auto_combat_fx"] += 1

    transitions: list[dict[str, Any]] = []
    for ws, we in raw_windows:
        gating["intervention_windows"] += 1
        idx_before = max(0, ws - 1)
        idx_after = min(n - 1, we + 2)
        if idx_after <= idx_before:
            continue

        win_sigs = frame_signals[ws : we + 1]
        grid_sigs = [s for s in win_sigs if s["has_grid"]]
        wheel_sigs = [s for s in win_sigs if s["has_wheel"]]

        # Compare bottom operator dock before vs after to confirm operator deployment & pickup slot.
        dock_diff, dock_pt = _roi_diff_and_centroid(
            samples[idx_before][1],
            samples[idx_after][1],
            (0.05, 0.80, 0.99, 0.99),
            pixel_threshold=22,
        )
        bf_diff, bf_pt = _roi_diff_and_centroid(
            samples[idx_before][1],
            samples[idx_after][1],
            (0.14, 0.14, 0.86, 0.78),
            pixel_threshold=24,
        )

        is_deploy = bool(grid_sigs) or dock_diff >= 0.025
        if is_deploy:
            # Determine target tile (tx, ty): prefer newly placed operator / orange preview center.
            peak_grid = max(grid_sigs, key=lambda s: s["green_ratio"] + 2.0 * s["orange_ratio"]) if grid_sigs else win_sigs[0]
            peak_wheel = max(wheel_sigs, key=lambda s: s["red_cancel_ratio"] + s["white_line_ratio"]) if wheel_sigs else None

            # Prefer the glowing orange deployment tile preview when visible (avoids tutorial popup centroids).
            tile_pt = peak_grid.get("orange_pt") or bf_pt or (peak_wheel.get("orange_pt") if peak_wheel else None) or peak_grid.get("green_pt")
            if tile_pt is None:
                continue
            start_pt = dock_pt if dock_pt is not None else (920, 915)
            if start_pt[1] < 780:
                start_pt = (start_pt[0], 915)

            # Phase 1: Operator Deploy Drag (bottom dock -> battlefield tile)
            mid_idx_1 = int(peak_grid["idx"])
            after_idx_1 = int(peak_wheel["idx"]) if peak_wheel is not None and int(peak_wheel["idx"]) > idx_before else idx_after
            diff_1 = compute_screen_diff(samples[idx_before][1], samples[after_idx_1][1])
            transitions.append(
                {
                    "ts_ms": int(samples[mid_idx_1][0]),
                    "arr_before": samples[idx_before][1],
                    "arr_mid": samples[mid_idx_1][1],
                    "arr_after": samples[after_idx_1][1],
                    "action_dsl": format_drag_action(start_pt[0], start_pt[1], tile_pt[0], tile_pt[1]),
                    "screen_diff": max(diff_1, 0.04),
                    "step_mode": "think",
                    "tags": [
                        "walkthrough_video",
                        "v2_inverse_dynamics",
                        "weak_inferred_drag",
                        "arknights_deploy_drag",
                    ],
                }
            )
            gating["emitted_drag"] += 1
            gating["emitted_deploy_drag"] += 1

            # Phase 2: 4-Way Facing Direction Drag (tile center -> cardinal facing vector)
            if peak_wheel is not None and idx_after > int(peak_wheel["idx"]):
                w_idx = int(peak_wheel["idx"])
                # Estimate facing direction from orange range cone relative to tile center.
                dir_hint = peak_wheel.get("orange_pt") or peak_grid.get("orange_pt")
                if dir_hint is not None and math.hypot(dir_hint[0] - tile_pt[0], dir_hint[1] - tile_pt[1]) < 15:
                    # Fallback when orange cone overlaps tile center: infer from red cancel X offset (X is always top-left of wheel).
                    dir_hint = (tile_pt[0] - 130, tile_pt[1])
                dir_end = _snap_cardinal_direction(tile_pt, dir_hint, radius=135)
                diff_2 = compute_screen_diff(samples[w_idx][1], samples[idx_after][1])
                transitions.append(
                    {
                        "ts_ms": int(samples[w_idx][0]),
                        "arr_before": samples[w_idx][1],
                        "arr_mid": samples[min(idx_after - 1, w_idx)][1],
                        "arr_after": samples[idx_after][1],
                        "action_dsl": format_drag_action(tile_pt[0], tile_pt[1], dir_end[0], dir_end[1]),
                        "screen_diff": max(diff_2, 0.04),
                        "step_mode": "think",
                        "tags": [
                            "walkthrough_video",
                            "v2_inverse_dynamics",
                            "weak_inferred_drag",
                            "arknights_direction_drag",
                        ],
                    }
                )
                gating["emitted_drag"] += 1
                gating["emitted_direction_drag"] += 1
        else:
            # Operator selected in bullet-time without deploying from dock -> skill activation / tactical click.
            peak_sig = max(win_sigs, key=lambda s: s["left_drop"] + 50.0 * s["orange_ratio"])
            click_pt = bf_pt or peak_sig.get("orange_pt") or (520, 500)
            diff_c = compute_screen_diff(samples[idx_before][1], samples[idx_after][1])
            if diff_c >= 0.015:
                transitions.append(
                    {
                        "ts_ms": int(samples[int(peak_sig["idx"])][0]),
                        "arr_before": samples[idx_before][1],
                        "arr_mid": samples[int(peak_sig["idx"])][1],
                        "arr_after": samples[idx_after][1],
                        "action_dsl": format_click_action(click_pt[0], click_pt[1], button="left"),
                        "screen_diff": diff_c,
                        "step_mode": "think",
                        "tags": [
                            "walkthrough_video",
                            "v2_inverse_dynamics",
                            "weak_inferred_click",
                            "arknights_skill_click",
                        ],
                    }
                )
                gating["emitted_click"] += 1

    return transitions, gating


def _is_hearthstone_active_turn(small_rgb: np.ndarray) -> tuple[bool, float]:
    """Check whether Hearthstone End Turn button (`x:0.765..0.848, y:0.420..0.495`) is active yellow/green."""
    roi, _, _ = _roi_slice(small_rgb, 0.765, 0.420, 0.848, 0.495)
    if roi.size == 0:
        return True, 0.0
    hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
    # Active End Turn glows yellow/amber (H:15..42) or bright emerald green (H:43..85) with S>=70, V>=90
    active_mask = (hsv[:, :, 0] >= 15) & (hsv[:, :, 0] <= 88) & (hsv[:, :, 1] >= 70) & (hsv[:, :, 2] >= 90)
    ratio = float(np.mean(active_mask))
    return ratio >= 0.14, round(ratio, 4)


def _extract_card_v2_interventions(
    samples: Sequence[tuple[int, np.ndarray]],
    *,
    game_id: str = "hearthstone",
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Channel 3b v2 inverse-dynamics extractor for card games (Hearthstone OB / POV).

    Filters out opponent-turn plays and diffuse spell/particle FX animations; emits triplet
    `(frame_before, frame_mid, frame_after)` `ACT drag=x1,y1->x2,y2` and `ACT click=x,y`
    candidates when bottom-player intervention signals occur:
      - Bottom hand card pickup -> board landing (`card_drag_play`)
      - Targeting arrow / friendly-to-enemy attack (`minion_attack_drag`)
      - End Turn button transition (`end_turn_click`) or Hero Power / Discover click (`ui_button_click`)
    """
    n = len(samples)
    gating = {
        "frames_analyzed": n,
        "dropped_opponent_turn": 0,
        "dropped_auto_combat_fx": 0,
        "emitted_drag": 0,
        "emitted_click": 0,
        "emitted_end_turn": 0,
    }
    if n < 3:
        return [], gating

    small_frames = [cv2.resize(arr, (320, 180), interpolation=cv2.INTER_AREA) for _, arr in samples]
    is_hs = "hearthstone" in str(game_id or "").strip().lower()

    turn_flags: list[bool] = []
    if is_hs:
        raw_flags = [_is_hearthstone_active_turn(sf)[0] for sf in small_frames]
        # If no frame in the clip ever shows an active End Turn glow (e.g. cropped synthetic test), stay permissive.
        if any(raw_flags):
            turn_flags = raw_flags
        else:
            turn_flags = [True] * n
    else:
        turn_flags = [True] * n

    transitions: list[dict[str, Any]] = []
    cooldown_until_ms = -1

    i = 0
    while i < n - 2:
        ts_i = samples[i][0]
        if ts_i < cooldown_until_ms:
            i += 1
            continue

        if not turn_flags[i]:
            d_opp = compute_screen_diff(small_frames[i], small_frames[i + 1])
            if d_opp >= 0.015:
                gating["dropped_opponent_turn"] += 1
            i += 1
            continue

        # Check End-Turn button click transition (active -> inactive turn)
        if is_hs and turn_flags[i] and i + 2 < n and not turn_flags[i + 1] and not turn_flags[i + 2]:
            et_diff, et_pt = _roi_diff_and_centroid(
                small_frames[i],
                small_frames[i + 2],
                (0.755, 0.405, 0.855, 0.510),
                pixel_threshold=18,
            )
            if et_diff >= 0.06:
                cx, cy = et_pt or (806, 458)
                transitions.append(
                    {
                        "ts_ms": int(samples[i + 1][0]),
                        "arr_before": samples[i][1],
                        "arr_mid": samples[i + 1][1],
                        "arr_after": samples[i + 2][1],
                        "action_dsl": format_click_action(cx, cy, button="left"),
                        "screen_diff": compute_screen_diff(samples[i][1], samples[i + 2][1]),
                        "step_mode": "think",
                        "tags": [
                            "walkthrough_video",
                            "v2_inverse_dynamics",
                            "weak_inferred_click",
                            "end_turn_click",
                        ],
                    }
                )
                gating["emitted_click"] += 1
                gating["emitted_end_turn"] += 1
                cooldown_until_ms = samples[i + 2][0] + 600
                i += 2
                continue

        # Look ahead over a 0.4s..2.2s window to capture full drag-and-settle trajectory.
        look_end = i + 1
        while look_end + 1 < n and (samples[look_end][0] - ts_i) < 1600:
            look_end += 1

        # Compute step delta from i -> i+1 and i -> look_end
        hand_diff_short, hand_pt_short = _roi_diff_and_centroid(
            small_frames[i],
            small_frames[min(n - 1, i + 2)],
            (0.20, 0.78, 0.76, 0.99),
            pixel_threshold=22,
        )
        hand_diff_full, hand_pt_full = _roi_diff_and_centroid(
            small_frames[i],
            small_frames[look_end],
            (0.20, 0.78, 0.76, 0.99),
            pixel_threshold=24,
        )
        board_diff_full, board_pt_full = _roi_diff_and_centroid(
            small_frames[i],
            small_frames[look_end],
            (0.18, 0.16, 0.82, 0.74),
            pixel_threshold=24,
        )
        global_diff = compute_screen_diff(small_frames[i], small_frames[look_end])

        # Filter out massive screen-wide red spell explosion FX (> 0.35 global diff without clean hand pickup)
        if global_diff > 0.36 and hand_diff_short < 0.08:
            gating["dropped_auto_combat_fx"] += 1
            i += 1
            continue

        # Scan intermediate frames (i+1 .. look_end-1) for targeting arrow or peak mid-flight drag frame.
        best_mid_idx = min(look_end - 1, max(i + 1, (i + look_end) // 2))
        best_mid_score = -1.0
        best_arrow_ratio = 0.0
        best_arrow_pt: tuple[int, int] | None = None
        for m_idx in range(i + 1, look_end):
            # Red targeting arrow (localized, NOT a giant red spell blast covering >12% of board)
            ar_ratio, ar_pt = _detect_color_mask_centroid(
                small_frames[m_idx],
                (0.20, 0.16, 0.80, 0.76),
                hsv_ranges=[((0, 155, 145), (9, 255, 255)), ((171, 155, 145), (180, 255, 255))],
                min_pixels=14,
            )
            valid_arrow = 0.0018 <= ar_ratio <= 0.095
            mid_board_diff, _ = _roi_diff_and_centroid(
                small_frames[i],
                small_frames[m_idx],
                (0.18, 0.20, 0.82, 0.80),
                pixel_threshold=24,
            )
            score = (3.5 * ar_ratio if valid_arrow else 0.0) + mid_board_diff
            if score > best_mid_score:
                best_mid_score = score
                best_mid_idx = m_idx
                if valid_arrow:
                    best_arrow_ratio = ar_ratio
                    best_arrow_pt = ar_pt

        # Case 1: Card Play Drag (bottom hand changes + board/target changes with clear upward vector)
        if max(hand_diff_short, hand_diff_full) >= 0.045 and board_diff_full >= 0.025:
            start_pt = hand_pt_short or hand_pt_full
            end_pt = best_arrow_pt or board_pt_full
            if start_pt is not None and end_pt is not None:
                dist = math.hypot(end_pt[0] - start_pt[0], end_pt[1] - start_pt[1])
                if dist >= 85.0 and start_pt[1] > end_pt[1] + 50:
                    transitions.append(
                        {
                            "ts_ms": int(samples[best_mid_idx][0]),
                            "arr_before": samples[i][1],
                            "arr_mid": samples[best_mid_idx][1],
                            "arr_after": samples[look_end][1],
                            "action_dsl": format_drag_action(start_pt[0], start_pt[1], end_pt[0], end_pt[1]),
                            "screen_diff": max(global_diff, 0.035),
                            "step_mode": "think",
                            "tags": [
                                "walkthrough_video",
                                "v2_inverse_dynamics",
                                "weak_inferred_drag",
                                "card_drag_play",
                            ],
                        }
                    )
                    gating["emitted_drag"] += 1
                    cooldown_until_ms = samples[look_end][0] + 500
                    i = look_end
                    continue

        # Case 2: Minion / Hero Attack Drag (localized red targeting arrow OR paired friendly->enemy row delta)
        # Exclude far-left `x < 0.36` where Hearthstone displays enlarged card-play preview overlays.
        friendly_diff, friendly_pt = _roi_diff_and_centroid(
            small_frames[i],
            small_frames[look_end],
            (0.35, 0.46, 0.78, 0.70),
            pixel_threshold=24,
        )
        enemy_diff, enemy_pt = _roi_diff_and_centroid(
            small_frames[i],
            small_frames[look_end],
            (0.35, 0.16, 0.78, 0.45),
            pixel_threshold=24,
        )
        if (
            (best_arrow_ratio >= 0.0020 and friendly_diff >= 0.015 and enemy_diff >= 0.015)
            or (0.030 <= friendly_diff <= 0.28 and 0.030 <= enemy_diff <= 0.28 and hand_diff_full < 0.04)
        ):
            if friendly_pt is not None and enemy_pt is not None:
                dist = math.hypot(enemy_pt[0] - friendly_pt[0], enemy_pt[1] - friendly_pt[1])
                if dist >= 90.0:
                    transitions.append(
                        {
                            "ts_ms": int(samples[best_mid_idx][0]),
                            "arr_before": samples[i][1],
                            "arr_mid": samples[best_mid_idx][1],
                            "arr_after": samples[look_end][1],
                            "action_dsl": format_drag_action(
                                friendly_pt[0], friendly_pt[1], enemy_pt[0], enemy_pt[1]
                            ),
                            "screen_diff": max(global_diff, 0.035),
                            "step_mode": "think",
                            "tags": [
                                "walkthrough_video",
                                "v2_inverse_dynamics",
                                "weak_inferred_drag",
                                "minion_attack_drag",
                            ],
                        }
                    )
                    gating["emitted_drag"] += 1
                    cooldown_until_ms = samples[look_end][0] + 500
                    i = look_end
                    continue

        # Case 3: Localized Hero Power click (`x:0.54..0.64, y:0.68..0.82`)
        hp_diff, hp_pt = _roi_diff_and_centroid(
            small_frames[i],
            small_frames[min(n - 1, i + 3)],
            (0.54, 0.68, 0.64, 0.82),
            pixel_threshold=24,
        )
        if hp_diff >= 0.14 and hp_pt is not None and hand_diff_short < 0.04:
            mid_c = min(n - 1, i + 1)
            aft_c = min(n - 1, i + 3)
            transitions.append(
                {
                    "ts_ms": int(samples[mid_c][0]),
                    "arr_before": samples[i][1],
                    "arr_mid": samples[mid_c][1],
                    "arr_after": samples[aft_c][1],
                    "action_dsl": format_click_action(hp_pt[0], hp_pt[1], button="left"),
                    "screen_diff": compute_screen_diff(samples[i][1], samples[aft_c][1]),
                    "step_mode": "think",
                    "tags": [
                        "walkthrough_video",
                        "v2_inverse_dynamics",
                        "weak_inferred_click",
                        "hero_power_click",
                    ],
                }
            )
            gating["emitted_click"] += 1
            cooldown_until_ms = samples[aft_c][0] + 600
            i = aft_c
            continue

        # Otherwise count non-trivial animation drift as gated-out FX noise.
        if compute_screen_diff(small_frames[i], small_frames[i + 1]) >= 0.015:
            gating["dropped_auto_combat_fx"] += 1
        i += 1

    return transitions, gating


def _extract_legacy_v1_transitions(
    samples: Sequence[tuple[int, np.ndarray]],
    *,
    stable_threshold: float = 0.012,
    transition_threshold: float = 0.035,
) -> list[dict[str, Any]]:
    """Original Channel 3b v1 plateau transition extractor (kept 100% backward compatible)."""
    plateaus: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    p_start_ms, p_first_arr = samples[0]
    p_last_ms, p_last_arr = samples[0]

    for ts_ms, arr in samples[1:]:
        diff_prev = compute_screen_diff(p_last_arr, arr)
        if diff_prev < stable_threshold:
            p_last_ms = ts_ms
            p_last_arr = arr
        else:
            plateaus.append((p_start_ms, p_last_ms, p_first_arr, p_last_arr))
            p_start_ms = ts_ms
            p_last_ms = ts_ms
            p_first_arr = arr
            p_last_arr = arr
    plateaus.append((p_start_ms, p_last_ms, p_first_arr, p_last_arr))

    transitions: list[dict[str, Any]] = []
    for i in range(len(plateaus) - 1):
        _, a_end_ms, _, a_arr = plateaus[i]
        b_start_ms, _, b_arr, _ = plateaus[i + 1]
        diff = compute_screen_diff(a_arr, b_arr)
        if diff < transition_threshold:
            continue

        change = detect_change_bbox(a_arr, b_arr)
        if (
            change is not None
            and 0.002 <= change["changed_area_ratio"] <= 0.18
            and change["largest_area_ratio"] <= 0.18
        ):
            cx, cy = change["centroid"]
            action_dsl = format_click_action(cx, cy, button="left")
            tags = ["walkthrough_video", "weak_inferred_click"]
            step_mode = "think"
        else:
            action_dsl = format_wait_action(300)
            tags = ["walkthrough_video", "scene_transition"]
            step_mode = "think"

        transitions.append(
            {
                "ts_ms": int((a_end_ms + b_start_ms) // 2),
                "arr_before": a_arr,
                "arr_mid": None,
                "arr_after": b_arr,
                "action_dsl": action_dsl,
                "screen_diff": diff,
                "step_mode": step_mode,
                "tags": tags,
            }
        )
    return transitions


def extract_walkthrough_video(
    *,
    video_path: Path,
    genre: Genre,
    game_id: str,
    cfg: FlywheelConfig,
    db: FlywheelDB,
    sample_fps: float | None = None,
    stable_threshold: float = 0.012,
    transition_threshold: float = 0.035,
    max_events_per_episode: int = 180,
    enable_v2: bool | None = None,
    view_mode: ViewMode | None = None,
    mask_profile: str | None = None,
    outcome_hint: str | None = None,
    min_scene_segment_sec: float = 2.0,
    ocr_fn: Callable[[Path], str] | None = None,
    max_frame_side_override: int | None = None,
) -> dict[str, Any]:
    """Extract state transitions (v1 plateau or v2 Scene Gate + OB Mask + Triplet `drag`) from an MP4 video."""
    video_path = video_path.resolve()
    source_ref = f"walkthrough:{genre}:{game_id}:{video_path.name}"
    if db.has_source_ref(source_ref) or db.has_source_ref(f"{source_ref}:chunk0"):
        return {"episodes_created": 0, "events_created": 0, "skipped_existing": 1}

    provenance = load_video_provenance_manifest(video_path)
    eff_view_mode: str = (
        str(view_mode)
        if view_mode is not None
        else str((provenance or {}).get("view_mode") or "pov")
    )
    eff_mask_profile: str | None = (
        mask_profile
        if mask_profile is not None
        else ((provenance or {}).get("mask_profile") or None)
    )
    eff_outcome_hint: str | None = (
        outcome_hint
        if outcome_hint is not None
        else ((provenance or {}).get("outcome_hint") or None)
    )

    use_v2 = (
        bool(enable_v2)
        if enable_v2 is not None
        else bool(
            (provenance and provenance.get("schema_version") == "channel3b.v2")
            or eff_view_mode == "tournament_ob"
            or genre == "strategy"
            or str(game_id or "").strip().lower() in {"hearthstone", "arknights"}
        )
    )

    if sample_fps is not None:
        eff_fps = float(sample_fps)
    elif use_v2:
        eff_fps = 8.0 if (genre == "strategy" or "arknights" in str(game_id).lower()) else 5.0
    else:
        eff_fps = 2.0

    samples = _sample_video_frames(video_path, sample_fps=eff_fps)
    if len(samples) < 2:
        return {"episodes_created": 0, "events_created": 0}

    scene_gate_meta: dict[str, Any] | None = None
    mask_meta: dict[str, Any] = {
        "view_mode": eff_view_mode,
        "mask_profile": eff_mask_profile or "none",
        "spectator_masked": False,
        "regions": [],
    }
    raw_audit_sample: np.ndarray | None = None
    masked_audit_sample: np.ndarray | None = None
    v2_gating_stats: dict[str, int] = {}
    detected_outcome: str | None = None

    if use_v2:
        kept_raw, _decisions, gate_summary = filter_gameplay_frames(
            samples,
            genre=genre,
            game_id=game_id,
            view_mode=eff_view_mode,
            min_segment_sec=min_scene_segment_sec,
        )
        scene_gate_meta = gate_summary.to_dict()
        detected_outcome = gate_summary.detected_outcome
        if len(kept_raw) < 2:
            return {
                "episodes_created": 0,
                "events_created": 0,
                "pipeline_version": "v2",
                "scene_gate": scene_gate_meta,
            }

        # Apply deterministic anti-leak spectator masking BEFORE diffing, intervention gating, OCR, or JPEG export!
        if eff_view_mode == "tournament_ob" or (eff_mask_profile and str(eff_mask_profile).lower() != "none"):
            masked_samples: list[tuple[int, np.ndarray]] = []
            for idx_s, (ts_ms, raw_arr) in enumerate(kept_raw):
                m_arr, m_info = apply_spectator_mask(
                    raw_arr,
                    view_mode=eff_view_mode,
                    mask_profile=eff_mask_profile,
                    game_id=game_id,
                )
                if idx_s == 0:
                    mask_meta = m_info
                    raw_audit_sample = raw_arr
                    masked_audit_sample = m_arr
                masked_samples.append((ts_ms, m_arr))
            working_samples = masked_samples
        else:
            working_samples = kept_raw

        if genre == "strategy" or "arknights" in str(game_id).lower():
            transitions, v2_gating_stats = _extract_strategy_v2_interventions(working_samples)
        else:
            transitions, v2_gating_stats = _extract_card_v2_interventions(
                working_samples,
                game_id=game_id,
            )
    else:
        transitions = _extract_legacy_v1_transitions(
            samples,
            stable_threshold=stable_threshold,
            transition_threshold=transition_threshold,
        )

    if not transitions:
        return {
            "episodes_created": 0,
            "events_created": 0,
            "pipeline_version": "v2" if use_v2 else "v1",
            "scene_gate": scene_gate_meta,
            "v2_gating_stats": v2_gating_stats,
        }

    # Resolve episode outcome metadata for direct M6 `evaluate_episode_outcome_gate` linkage.
    # Rule: explicit victory banner or explicit `win` hint => `win`; defeat => `loss`; truncated clip => `truncated` (never forged as `win`).
    resolved_outcome = (
        str(detected_outcome).strip().lower()
        if detected_outcome
        else (str(eff_outcome_hint).strip().lower() if eff_outcome_hint else ("truncated" if use_v2 else ""))
    )
    is_win = resolved_outcome in {"win", "won", "victory", "completed"}

    digest = hashlib.sha1(str(video_path).encode("utf-8")).hexdigest()[:8]
    stem = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in video_path.stem)[:32]
    chunks = [
        transitions[i : i + max_events_per_episode]
        for i in range(0, len(transitions), max_events_per_episode)
    ]

    max_side = int(max_frame_side_override or (960 if use_v2 else cfg.max_frame_side))
    stats: dict[str, Any] = {
        "episodes_created": 0,
        "events_created": 0,
        "pipeline_version": "v2" if use_v2 else "v1",
        "episode_ids": [],
        "outcome": resolved_outcome or None,
        "spectator_masked": bool(mask_meta.get("spectator_masked")),
        "mask_profile": mask_meta.get("mask_profile"),
        "scene_gate": scene_gate_meta,
        "v2_gating_stats": v2_gating_stats,
    }

    for c_idx, chunk in enumerate(chunks):
        ep_id = f"wt_{game_id}_{stem}_{digest}_c{c_idx:03d}"
        ep_ref = f"{source_ref}:chunk{c_idx}"
        ep_dir = cfg.raw_episodes_dir / genre / game_id / ep_id
        frames_dir = ep_dir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)

        mask_audit_rel: str | None = None
        if raw_audit_sample is not None and masked_audit_sample is not None:
            cmp_path = ep_dir / "mask_audit_compare.jpg"
            save_mask_comparison(raw_audit_sample, masked_audit_sample, cmp_path)
            mask_audit_rel = "mask_audit_compare.jpg"

        saved_events: list[dict[str, Any]] = []
        for seq, item in enumerate(chunk):
            fb_rel = f"frames/ev_{seq:04d}_before.jpg"
            fa_rel = f"frames/ev_{seq:04d}_after.jpg"
            fm_rel: str | None = None

            resize_and_save_jpeg(
                item["arr_before"],
                ep_dir / fb_rel,
                max_side=max_side,
                quality=cfg.jpeg_quality,
            )
            if item.get("arr_mid") is not None:
                fm_rel = f"frames/ev_{seq:04d}_mid.jpg"
                resize_and_save_jpeg(
                    item["arr_mid"],
                    ep_dir / fm_rel,
                    max_side=max_side,
                    quality=cfg.jpeg_quality,
                )
            resize_and_save_jpeg(
                item["arr_after"],
                ep_dir / fa_rel,
                max_side=max_side,
                quality=cfg.jpeg_quality,
            )

            ocr_text: str | None = None
            if ocr_fn is not None:
                try:
                    raw_ocr = ocr_fn(ep_dir / fb_rel)
                    if isinstance(raw_ocr, str) and raw_ocr.strip():
                        ocr_text = raw_ocr.strip()[:600]
                except Exception:  # noqa: BLE001
                    ocr_text = None

            saved_events.append(
                {
                    "seq": seq,
                    "ts_ms": item["ts_ms"],
                    "frame_before": fb_rel,
                    "frame_mid": fm_rel,
                    "frame_after": fa_rel,
                    "action_dsl": item["action_dsl"],
                    "screen_diff": item["screen_diff"],
                    "step_mode": item["step_mode"],
                    "ocr_text": ocr_text,
                    "tags": item["tags"],
                }
            )

        meta: dict[str, Any] = {
            "episode_id": ep_id,
            "source": "walkthrough_video",
            "pipeline_version": "v2" if use_v2 else "v1",
            "genre": genre,
            "game_id": game_id,
            "video_file": str(video_path),
            "chunk_index": c_idx,
            "view_mode": eff_view_mode,
            "mask_profile": mask_meta.get("mask_profile", "none"),
            "spectator_masked": bool(mask_meta.get("spectator_masked")),
            "mask_regions": mask_meta.get("regions", []),
            "mask_audit_compare": mask_audit_rel,
            "outcome": resolved_outcome,
            "won": is_win,
            "objectiveScore": 1.0 if is_win else 0.0,
            "milestoneAdvanced": is_win,
            "provenance": provenance,
            "scene_gate": scene_gate_meta,
            "v2_gating_stats": v2_gating_stats,
        }
        (ep_dir / "meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (ep_dir / "events.jsonl").write_text(
            "\n".join(json.dumps(ev, ensure_ascii=False) for ev in saved_events) + "\n",
            encoding="utf-8",
        )
        inserted = db.upsert_episode_with_events(
            episode_id=ep_id,
            source="walkthrough_video",
            genre=genre,
            game_id=game_id,
            raw_dir=str(ep_dir),
            source_ref=ep_ref,
            meta=meta,
            events=saved_events,
        )
        if inserted:
            stats["episodes_created"] += 1
            stats["events_created"] += len(saved_events)
            stats["episode_ids"].append(ep_id)

    db.set_cursor(f"walkthrough:{video_path}", "walkthrough_video", "done", stats)
    return stats


def scan_inbox_videos(*, cfg: FlywheelConfig, db: FlywheelDB) -> dict[str, int]:
    """Scan `<data_root>/inbox_videos/<genre>/<game_id>/*.mp4` for unimported videos."""
    totals = {"videos_scanned": 0, "episodes_created": 0, "events_created": 0}
    inbox = cfg.inbox_videos_dir
    if not inbox.is_dir():
        return totals

    valid_genre_set = set(VALID_GENRES)
    for genre_dir in sorted(inbox.iterdir()):
        if not genre_dir.is_dir() or genre_dir.name not in valid_genre_set:
            continue
        genre: Genre = genre_dir.name  # type: ignore[assignment]
        for game_dir in sorted(genre_dir.iterdir()):
            if not game_dir.is_dir():
                continue
            for vid in sorted(game_dir.glob("*.mp4")):
                cursor = db.get_cursor(f"walkthrough:{vid.resolve()}")
                if cursor and cursor.get("status") == "done":
                    continue
                totals["videos_scanned"] += 1
                res = extract_walkthrough_video(
                    video_path=vid,
                    genre=genre,
                    game_id=game_dir.name,
                    cfg=cfg,
                    db=db,
                )
                totals["episodes_created"] += int(res.get("episodes_created", 0))
                totals["events_created"] += int(res.get("events_created", 0))
    return totals
