"""Channel 3b v2 (D2): Broadcast Scene Gate & Tournament OB Anti-Leak Masking."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw

from flywheel.image_utils import load_rgb_array


@dataclass(frozen=True)
class MaskRegion:
    """Normalized `[0.0, 1.0]` rectangular occlusion zone for anti-leak spectator masking."""

    label: str
    reason: str
    x1: float
    y1: float
    x2: float
    y2: float

    def to_pixel_box(self, width: int, height: int) -> tuple[int, int, int, int]:
        px1 = max(0, min(width, int(round(self.x1 * width))))
        py1 = max(0, min(height, int(round(self.y1 * height))))
        px2 = max(px1, min(width, int(round(self.x2 * width))))
        py2 = max(py1, min(height, int(round(self.y2 * height))))
        return px1, py1, px2, py2

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Deterministic anti-leak mask profiles calibrated to broadcast layouts.
MASK_PROFILES: dict[str, tuple[MaskRegion, ...]] = {
    "none": (),
    # 2026 Hearthstone Gold Open / standard tournament OB layout (16:9):
    # - Top center inset box exposes opponent's face-up hand (must be 100% occluded).
    # - Left sidebar carries both players' live webcams, heart-rate overlays, and nameplates.
    # - Right sidebar carries tournament score/deck-count overlay (keeps End Turn & deck intact).
    "hearthstone_tournament_ob": (
        MaskRegion(
            label="opponent_open_hand",
            reason="occlude_opponent_faceup_cards_in_tournament_ob",
            x1=0.330,
            y1=0.000,
            x2=0.668,
            y2=0.125,
        ),
        MaskRegion(
            label="player_cams_left",
            reason="occlude_player_webcams_and_broadcast_left_bar",
            x1=0.000,
            y1=0.000,
            x2=0.146,
            y2=1.000,
        ),
        MaskRegion(
            label="broadcast_overlay_right",
            reason="occlude_broadcast_score_and_deck_sidebar",
            x1=0.865,
            y1=0.000,
            x2=1.000,
            y2=1.000,
        ),
    ),
    "generic_tournament_ob": (
        MaskRegion(
            label="opponent_open_hand",
            reason="occlude_opponent_open_hand_top_strip",
            x1=0.250,
            y1=0.000,
            x2=0.750,
            y2=0.140,
        ),
        MaskRegion(
            label="player_cam_left",
            reason="occlude_left_broadcast_cam",
            x1=0.000,
            y1=0.000,
            x2=0.140,
            y2=1.000,
        ),
        MaskRegion(
            label="player_cam_right",
            reason="occlude_right_broadcast_cam",
            x1=0.860,
            y1=0.000,
            x2=1.000,
            y2=1.000,
        ),
    ),
}


def get_mask_regions(
    *,
    view_mode: str = "pov",
    mask_profile: str | None = None,
    game_id: str = "",
    custom_regions: Sequence[MaskRegion] | None = None,
) -> tuple[str, tuple[MaskRegion, ...]]:
    """Resolve effective mask profile name and MaskRegion tuple."""
    if custom_regions:
        return (mask_profile or "custom"), tuple(custom_regions)
    vm = str(view_mode or "pov").strip().lower()
    prof = str(mask_profile or "").strip().lower()
    if prof and prof in MASK_PROFILES:
        return prof, MASK_PROFILES[prof]
    if vm != "tournament_ob":
        return "none", ()
    gid = str(game_id or "").strip().lower()
    if "hearthstone" in gid or gid in {"hs", "lushi"}:
        return "hearthstone_tournament_ob", MASK_PROFILES["hearthstone_tournament_ob"]
    return "generic_tournament_ob", MASK_PROFILES["generic_tournament_ob"]


def apply_spectator_mask(
    frame: np.ndarray | Image.Image | Path | str,
    *,
    view_mode: str = "pov",
    mask_profile: str | None = None,
    game_id: str = "",
    custom_regions: Sequence[MaskRegion] | None = None,
    fill_rgb: tuple[int, int, int] = (18, 20, 24),
    border_rgb: tuple[int, int, int] = (46, 52, 62),
) -> tuple[np.ndarray, dict[str, Any]]:
    """Deterministically occlude opponent open-hand and player-cam overlays before saving/OCR/VLM."""
    arr = load_rgb_array(frame).copy()
    prof_name, regions = get_mask_regions(
        view_mode=view_mode,
        mask_profile=mask_profile,
        game_id=game_id,
        custom_regions=custom_regions,
    )
    h, w = arr.shape[:2]
    applied: list[dict[str, Any]] = []
    for reg in regions:
        x1, y1, x2, y2 = reg.to_pixel_box(w, h)
        if x2 <= x1 or y2 <= y1:
            continue
        arr[y1:y2, x1:x2] = fill_rgb
        # Subtle 2px neutral border marks masked zones without introducing OCR text noise.
        cv2.rectangle(arr, (x1, y1), (max(x1, x2 - 1), max(y1, y2 - 1)), border_rgb, thickness=2)
        applied.append(
            {
                **reg.to_dict(),
                "pixel_box": [x1, y1, x2, y2],
            }
        )
    meta = {
        "view_mode": str(view_mode or "pov"),
        "mask_profile": prof_name,
        "spectator_masked": bool(applied),
        "regions": applied,
    }
    return arr, meta


def save_mask_comparison(
    raw_frame: np.ndarray | Image.Image | Path | str,
    masked_frame: np.ndarray | Image.Image | Path | str,
    out_path: Path,
    *,
    max_half_width: int = 640,
) -> Path:
    """Save a side-by-side Raw OB vs Anti-Leak Masked JPEG for visual zero-trust audit."""
    a = Image.fromarray(load_rgb_array(raw_frame))
    b = Image.fromarray(load_rgb_array(masked_frame))
    if a.width > max_half_width:
        nh = max(1, round(a.height * (max_half_width / float(a.width))))
        a = a.resize((max_half_width, nh), Image.Resampling.LANCZOS)
        b = b.resize((max_half_width, nh), Image.Resampling.LANCZOS)
    banner_h = 28
    canvas = Image.new("RGB", (a.width * 2 + 8, a.height + banner_h), (14, 16, 20))
    canvas.paste(a, (0, banner_h))
    canvas.paste(b, (a.width + 8, banner_h))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 6), "RAW OB FRAME (unmasked - opponent hand + cams exposed)", fill=(255, 130, 130))
    draw.text((a.width + 16, 6), "ANTI-LEAK MASKED FRAME (safe for SFT / OCR / VLM)", fill=(120, 240, 150))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="JPEG", quality=90)
    return out_path


@dataclass
class FrameSceneDecision:
    """Per-frame Scene Gate classification output."""

    ts_ms: int
    is_gameplay: bool
    scene_label: str  # 'gameplay' | 'fade_or_blank' | 'caster_or_closeup' | 'split_screen_overlay' | 'victory_banner' | 'defeat_banner' | 'non_gameplay_menu'
    confidence: float
    reasons: list[str] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)


@dataclass
class SceneGateSummary:
    """Aggregate Scene Gate filtering report for a video clip."""

    total_frames: int
    kept_frames: int
    dropped_frames: int
    kept_ratio: float
    drop_reasons: dict[str, int]
    kept_segments_ms: list[tuple[int, int]]
    detected_outcome: str | None = None
    outcome_evidence: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _compute_skin_ratio(rgb_roi: np.ndarray) -> float:
    """Estimate skin-tone area ratio in YCrCb space (detects caster desks / player closeups)."""
    if rgb_roi.size == 0:
        return 0.0
    ycrcb = cv2.cvtColor(rgb_roi, cv2.COLOR_RGB2YCrCb)
    y = ycrcb[:, :, 0]
    cr = ycrcb[:, :, 1]
    cb = ycrcb[:, :, 2]
    mask = (y >= 60) & (cr >= 135) & (cr <= 173) & (cb >= 80) & (cb <= 125)
    return float(np.mean(mask))


def _detect_split_screen_divider(small_rgb: np.ndarray) -> tuple[bool, float]:
    """Detect horizontal broadcast split-screen divider bar across center (e.g. dual-mulligan / VS)."""
    h, w = small_rgb.shape[:2]
    # Look for bright golden/white thin horizontal line near y=0.48..0.52 spanning central x=0.18..0.85
    mid_band = small_rgb[int(h * 0.47) : int(h * 0.53), int(w * 0.16) : int(w * 0.88)]
    above = small_rgb[int(h * 0.36) : int(h * 0.44), int(w * 0.16) : int(w * 0.88)]
    below = small_rgb[int(h * 0.56) : int(h * 0.64), int(w * 0.16) : int(w * 0.88)]
    if mid_band.size == 0 or above.size == 0 or below.size == 0:
        return False, 0.0
    row_means = np.mean(mid_band.astype(np.float32), axis=(1, 2))
    peak_row = float(np.max(row_means))
    surrounding = 0.5 * (float(np.mean(above)) + float(np.mean(below)))
    # Also check how many columns in the peak row are bright warm/white (>=160)
    peak_idx = int(np.argmax(row_means))
    peak_line = mid_band[peak_idx]
    bright_col_frac = float(np.mean(np.mean(peak_line, axis=1) >= 130.0))
    contrast = peak_row - surrounding
    is_split = bool(bright_col_frac >= 0.48 and contrast >= 45.0 and surrounding < 115.0)
    return is_split, round(contrast, 2)


def _detect_arknights_end_or_prep(small_rgb: np.ndarray) -> tuple[str | None, float]:
    """Heuristic visual detector for Arknights victory banner (`行动结束`), defeat, or prep screen."""
    h, w = small_rgb.shape[:2]
    # 1. Arknights 3-star victory screen (`行动结束` + 3 bright cyan star hexagons on dark left half).
    left_mid = small_rgb[int(h * 0.28) : int(h * 0.65), int(w * 0.04) : int(w * 0.44)]
    hsv_l = cv2.cvtColor(left_mid, cv2.COLOR_RGB2HSV)
    # Bright cyan star icons (H in [82..112], S>=110, V>=130) + dark background + bright white title text
    cyan_ratio = float(np.mean((hsv_l[:, :, 0] >= 82) & (hsv_l[:, :, 0] <= 112) & (hsv_l[:, :, 1] >= 110) & (hsv_l[:, :, 2] >= 130)))
    dark_bg_ratio = float(np.mean(hsv_l[:, :, 2] <= 55))
    white_text_ratio = float(np.mean((hsv_l[:, :, 1] <= 45) & (hsv_l[:, :, 2] >= 200)))
    # Top HUD during gameplay has enemy counter & 2X speed icon in top-right; victory screen is clean dark/char art
    top_right = small_rgb[0 : int(h * 0.14), int(w * 0.75) : int(w * 0.99)]
    tr_dark = float(np.mean(cv2.cvtColor(top_right, cv2.COLOR_RGB2GRAY) < 48))
    if cyan_ratio >= 0.012 and dark_bg_ratio >= 0.45 and white_text_ratio >= 0.025 and tr_dark >= 0.45:
        return "victory_banner", round(cyan_ratio, 4)

    # 2. Arknights stage prep / map selection screen: bright blue `开始行动` button at bottom-right
    # and bright light-gray tactical map at top-left (gameplay battlefield is darker slate!).
    br_btn = small_rgb[int(h * 0.84) : int(h * 0.98), int(w * 0.72) : int(w * 0.96)]
    hsv_br = cv2.cvtColor(br_btn, cv2.COLOR_RGB2HSV)
    blue_start_ratio = float(np.mean((hsv_br[:, :, 0] >= 92) & (hsv_br[:, :, 0] <= 122) & (hsv_br[:, :, 1] >= 120) & (hsv_br[:, :, 2] >= 120)))
    tl_map = small_rgb[int(h * 0.05) : int(h * 0.55), int(w * 0.02) : int(w * 0.45)]
    tl_bright = float(np.mean(cv2.cvtColor(tl_map, cv2.COLOR_RGB2GRAY)))
    if blue_start_ratio >= 0.16 and tl_bright >= 95.0:
        return "non_gameplay_menu", round(blue_start_ratio, 4)

    return None, 0.0


def classify_gameplay_frame(
    frame: np.ndarray | Image.Image | Path | str,
    *,
    ts_ms: int = 0,
    genre: str = "card",
    game_id: str = "",
    view_mode: str = "pov",
) -> FrameSceneDecision:
    """Classify whether a single raw frame shows active gameplay vs broadcast cutaway/non-gameplay."""
    arr = load_rgb_array(frame)
    small = cv2.resize(arr, (320, 180), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    mean_luma = float(np.mean(gray))
    std_luma = float(np.std(gray))
    metrics: dict[str, float] = {
        "mean_luma": round(mean_luma, 2),
        "std_luma": round(std_luma, 2),
    }

    # 1. Fade to black/white or blank solid frame.
    if mean_luma < 12.0 or mean_luma > 246.0 or std_luma < 12.0:
        return FrameSceneDecision(
            ts_ms=ts_ms,
            is_gameplay=False,
            scene_label="fade_or_blank",
            confidence=0.98,
            reasons=[f"blank_or_fade(mean={mean_luma:.1f},std={std_luma:.1f})"],
            metrics=metrics,
        )

    h, w = small.shape[:2]
    gid = str(game_id or "").strip().lower()
    vm = str(view_mode or "pov").strip().lower()

    # 2. Central skin-tone ratio (caster desk, stage hosts, full-screen player closeups).
    center_roi = small[int(h * 0.08) : int(h * 0.78), int(w * 0.16) : int(w * 0.84)]
    skin_ratio = _compute_skin_ratio(center_roi)
    metrics["center_skin_ratio"] = round(skin_ratio, 4)

    # 3. Tournament OB checks (Hearthstone / Card broadcasts).
    if vm == "tournament_ob" or "hearthstone" in gid:
        is_split, split_contrast = _detect_split_screen_divider(small)
        metrics["split_divider_contrast"] = split_contrast
        if is_split:
            return FrameSceneDecision(
                ts_ms=ts_ms,
                is_gameplay=False,
                scene_label="split_screen_overlay",
                confidence=0.93,
                reasons=[f"split_screen_mulligan_or_vs(contrast={split_contrast:.1f})"],
                metrics=metrics,
            )

        # Evaluate Hearthstone board geometry inside central arena [x:0.18..0.82, y:0.25..0.78]:
        # Real board has warm sand/wood arena floor + non-empty hand/hero HUD at bottom + low studio-skin ratio.
        board_roi = small[int(h * 0.28) : int(h * 0.72), int(w * 0.22) : int(w * 0.78)]
        r_ch = board_roi[:, :, 0].astype(np.float32)
        g_ch = board_roi[:, :, 1].astype(np.float32)
        b_ch = board_roi[:, :, 2].astype(np.float32)
        # Warm tan/parchment board pixels (wood/sand arena) vs dark studio/caster background
        warm_board_mask = (r_ch >= 75) & (g_ch >= 55) & (r_ch > b_ch + 10) & (r_ch - g_ch <= 65)
        warm_board_ratio = float(np.mean(warm_board_mask))
        board_mean = float(np.mean(board_roi))
        metrics["warm_board_ratio"] = round(warm_board_ratio, 4)
        metrics["board_mean"] = round(board_mean, 2)

        # In Hearthstone tournament OB, the studio caster desk & player cams have large central warm-wood wall
        # AND dark-blue/gray suits OR big faces, PLUS NO Hearthstone left history bar / bottom mana & hand strip.
        # Measure the distinctive dark-framed broadcast sidebars + bottom hand activity + low central-top skin.
        upper_center = small[int(h * 0.06) : int(h * 0.45), int(w * 0.20) : int(w * 0.80)]
        upper_skin = _compute_skin_ratio(upper_center)
        metrics["upper_center_skin_ratio"] = round(upper_skin, 4)

        # Check bottom-center player hero/hand strip (y=0.72..0.98, x=0.30..0.72) richness & saturation.
        bottom_hand = small[int(h * 0.72) : int(h * 0.98), int(w * 0.28) : int(w * 0.74)]
        hsv_bh = cv2.cvtColor(bottom_hand, cv2.COLOR_RGB2HSV)
        hand_sat_ratio = float(np.mean((hsv_bh[:, :, 1] >= 70) & (hsv_bh[:, :, 2] >= 75)))
        metrics["bottom_hand_sat_ratio"] = round(hand_sat_ratio, 4)

        # Caster desk / stage / cosplayer / full-screen player close-up signature:
        # Either large studio skin/orange-stage lighting without card hand OR dark-blue desk in lower half.
        # Specifically check for the `GOLD` caster desk lower bar (uniform brown wood desk across y=0.55..0.98)
        # or dark stage floor (bottom_mean < 45).
        bottom_full = small[int(h * 0.68) : int(h * 0.98), int(w * 0.16) : int(w * 0.84)]
        bottom_mean = float(np.mean(bottom_full))
        metrics["bottom_mean"] = round(bottom_mean, 2)

        # Check top-left/bottom-left webcam border structure vs full-screen stage:
        # On live OB (e.g. hs_live_ob_raw), left column x=[0.00..0.135] is separated by a crisp vertical dark border
        # around x=0.135..0.145, AND the right column x=[0.87..1.00] is a dark slate sidebar (mean < 75)!
        right_sidebar = small[int(h * 0.10) : int(h * 0.90), int(w * 0.88) : int(w * 0.99)].astype(np.float32)
        right_sidebar_mean = float(np.mean(right_sidebar))
        right_sidebar_b_minus_r = float(np.mean(right_sidebar[:, :, 2] - right_sidebar[:, :, 0]))
        metrics["right_sidebar_mean"] = round(right_sidebar_mean, 2)
        metrics["right_sidebar_b_minus_r"] = round(right_sidebar_b_minus_r, 2)

        # Reject studio/stage/caster/player-closeup/splash cutaways:
        if upper_skin >= 0.16 and hand_sat_ratio < 0.25:
            return FrameSceneDecision(
                ts_ms=ts_ms,
                is_gameplay=False,
                scene_label="caster_or_closeup",
                confidence=0.92,
                reasons=[f"studio_skin_closeup(upper_skin={upper_skin:.3f},hand_sat={hand_sat_ratio:.3f})"],
                metrics=metrics,
            )
        if bottom_mean < 42.0 and warm_board_ratio < 0.25:
            return FrameSceneDecision(
                ts_ms=ts_ms,
                is_gameplay=False,
                scene_label="caster_or_closeup",
                confidence=0.88,
                reasons=[f"dark_stage_or_cutaway(bottom_mean={bottom_mean:.1f},warm_board={warm_board_ratio:.3f})"],
                metrics=metrics,
            )
        if vm == "tournament_ob":
            # Calibrated on live Hearthstone tournament OB (including desert/wood AND snowy/purple boards)
            # vs studio casters/splash/pick-ban:
            # Live OB arena has dark-navy right score sidebar (`20<=mean<=76`, `B-R>=-6`), rich bottom hand
            # (`hand_sat>=0.34`), and either warm arena (`warm>=0.42`) or bright snowy/purple board (`board_mean>=90`).
            is_ob_sidebar = (20.0 <= right_sidebar_mean <= 76.0) and (right_sidebar_b_minus_r >= -6.0)
            if right_sidebar_b_minus_r < -15.0 and warm_board_ratio < 0.48:
                return FrameSceneDecision(
                    ts_ms=ts_ms,
                    is_gameplay=False,
                    scene_label="caster_or_closeup",
                    confidence=0.95,
                    reasons=[
                        f"broadcast_studio_or_splash(warm={warm_board_ratio:.3f},right_b_r={right_sidebar_b_minus_r:.1f})"
                    ],
                    metrics=metrics,
                )
            board_ok = (warm_board_ratio >= 0.42) or (is_ob_sidebar and board_mean >= 90.0)
            if not board_ok or hand_sat_ratio < 0.34:
                return FrameSceneDecision(
                    ts_ms=ts_ms,
                    is_gameplay=False,
                    scene_label="non_gameplay_menu" if is_ob_sidebar else "caster_or_closeup",
                    confidence=0.91,
                    reasons=[
                        f"no_live_ob_board(warm={warm_board_ratio:.3f},board={board_mean:.1f},hand_sat={hand_sat_ratio:.3f})"
                    ],
                    metrics=metrics,
                )

        return FrameSceneDecision(
            ts_ms=ts_ms,
            is_gameplay=True,
            scene_label="gameplay",
            confidence=0.90,
            reasons=["hearthstone_board_ok"],
            metrics=metrics,
        )

    # 4. Arknights / Strategy tactical grid checks.
    if genre == "strategy" or "arknights" in gid:
        ak_label, ak_score = _detect_arknights_end_or_prep(small)
        if ak_label == "victory_banner":
            metrics["victory_cyan_ratio"] = ak_score
            return FrameSceneDecision(
                ts_ms=ts_ms,
                is_gameplay=False,
                scene_label="victory_banner",
                confidence=0.92,
                reasons=[f"arknights_victory_banner(cyan={ak_score:.4f})"],
                metrics=metrics,
            )
        if ak_label == "non_gameplay_menu":
            metrics["prep_blue_ratio"] = ak_score
            return FrameSceneDecision(
                ts_ms=ts_ms,
                is_gameplay=False,
                scene_label="non_gameplay_menu",
                confidence=0.90,
                reasons=[f"arknights_stage_prep_screen(blue_btn={ak_score:.4f})"],
                metrics=metrics,
            )
        if skin_ratio >= 0.22:
            return FrameSceneDecision(
                ts_ms=ts_ms,
                is_gameplay=False,
                scene_label="caster_or_closeup",
                confidence=0.88,
                reasons=[f"closeup_cutaway(skin={skin_ratio:.3f})"],
                metrics=metrics,
            )
        return FrameSceneDecision(
            ts_ms=ts_ms,
            is_gameplay=True,
            scene_label="gameplay",
            confidence=0.88,
            reasons=["strategy_battlefield_ok"],
            metrics=metrics,
        )

    # 5. Generic POV fallback.
    if skin_ratio >= 0.24:
        return FrameSceneDecision(
            ts_ms=ts_ms,
            is_gameplay=False,
            scene_label="caster_or_closeup",
            confidence=0.85,
            reasons=[f"high_skin_cutaway(skin={skin_ratio:.3f})"],
            metrics=metrics,
        )
    return FrameSceneDecision(
        ts_ms=ts_ms,
        is_gameplay=True,
        scene_label="gameplay",
        confidence=0.85,
        reasons=["gameplay_ok"],
        metrics=metrics,
    )


def detect_hearthstone_terminal_outcome(
    samples: Sequence[tuple[int, np.ndarray]],
    gameplay_mask: Sequence[bool],
) -> tuple[str | None, list[str]]:
    """Detect Hearthstone terminal win/loss from top (opponent) vs bottom (POV) hero portrait shatter.

    In Hearthstone (both POV and tournament OB), a game terminates when one hero portrait erupts in a
    bright golden-white starburst explosion right before transitioning to the post-game screen/cam:
    - Top hero portrait (`x:0.42..0.58, y:0.125..0.305`) explodes -> bottom POV player **wins** (`'win'`).
    - Bottom hero portrait (`x:0.42..0.58, y:0.675..0.865`) explodes -> bottom POV player **loses** (`'loss'`).
    Returns `(None, [])` if the clip ends mid-match without a clear terminal hero shatter.
    """
    n = len(samples)
    if n < 4:
        return None, []

    # Locate the end of the final gameplay segment.
    last_gp_idx = -1
    for i in range(n - 1, -1, -1):
        if i < len(gameplay_mask) and gameplay_mask[i]:
            last_gp_idx = i
            break
    if last_gp_idx < 2:
        return None, []

    end_ts = samples[last_gp_idx][0]
    # Examine a tail window up to 14s before gameplay ends (plus up to 2s after in case explosion tripped Scene Gate).
    tail_indices = [
        i
        for i in range(n)
        if (end_ts - 14000) <= samples[i][0] <= (end_ts + 2500)
    ]
    # Also compute a clean pre-tail baseline from gameplay frames 15s..35s earlier (or early gameplay frames).
    base_indices = [
        i
        for i in range(last_gp_idx)
        if gameplay_mask[i] and samples[i][0] < (end_ts - 14000)
    ]
    if not base_indices:
        base_indices = [i for i in range(max(1, last_gp_idx // 2)) if gameplay_mask[i]]
    if not tail_indices or not base_indices:
        return None, []

    def _hero_burst_metrics(arr: np.ndarray) -> tuple[float, float]:
        sm = cv2.resize(arr, (320, 180), interpolation=cv2.INTER_AREA)
        # Top (opponent) hero portrait ROI vs Bottom (POV) hero portrait ROI
        top_roi = sm[22:55, 134:186]
        bot_roi = sm[120:155, 134:186]
        def _flash_score(roi: np.ndarray) -> float:
            hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
            # Intense golden-white starburst flash during hero shatter (V>=205 and bright warm/white)
            r = roi[:, :, 0].astype(np.float32)
            g = roi[:, :, 1].astype(np.float32)
            bright_gold_white = (hsv[:, :, 2] >= 205) & (r >= 195) & (g >= 155)
            return float(np.mean(bright_gold_white))
        return _flash_score(top_roi), _flash_score(bot_roi)

    step = max(1, len(base_indices) // 10)
    base_scores = [_hero_burst_metrics(samples[i][1]) for i in base_indices[::step]]
    base_top = float(np.median([s[0] for s in base_scores]))
    base_bot = float(np.median([s[1] for s in base_scores]))

    peak_top_delta = 0.0
    peak_top_ts = 0
    peak_bot_delta = 0.0
    peak_bot_ts = 0
    for i in tail_indices:
        t_val, b_val = _hero_burst_metrics(samples[i][1])
        dt = max(0.0, t_val - base_top)
        db = max(0.0, b_val - base_bot)
        if dt > peak_top_delta:
            peak_top_delta = dt
            peak_top_ts = samples[i][0]
        if db > peak_bot_delta:
            peak_bot_delta = db
            peak_bot_ts = samples[i][0]

    # Require a clear, asymmetric starburst on one hero portrait (avoids symmetric board-wide AoE flashes).
    if peak_top_delta >= 0.16 and peak_top_delta >= max(peak_bot_delta * 1.55, peak_bot_delta + 0.08):
        return "win", [
            f"hearthstone_opponent_hero_shatter(top_delta={peak_top_delta:.3f},bot_delta={peak_bot_delta:.3f})@ts={peak_top_ts}ms"
        ]
    if peak_bot_delta >= 0.16 and peak_bot_delta >= max(peak_top_delta * 1.55, peak_top_delta + 0.08):
        return "loss", [
            f"hearthstone_player_hero_shatter(bot_delta={peak_bot_delta:.3f},top_delta={peak_top_delta:.3f})@ts={peak_bot_ts}ms"
        ]
    return None, []


def filter_gameplay_frames(
    samples: Sequence[tuple[int, np.ndarray]],
    *,
    genre: str = "card",
    game_id: str = "",
    view_mode: str = "pov",
    min_segment_sec: float = 2.0,
    smooth_window: int = 3,
) -> tuple[list[tuple[int, np.ndarray]], list[FrameSceneDecision], SceneGateSummary]:
    """Run Scene Gate over sampled frames with temporal smoothing and segment duration hysteresis."""
    if not samples:
        empty = SceneGateSummary(
            total_frames=0,
            kept_frames=0,
            dropped_frames=0,
            kept_ratio=0.0,
            drop_reasons={},
            kept_segments_ms=[],
        )
        return [], [], empty

    raw_decisions = [
        classify_gameplay_frame(arr, ts_ms=ts_ms, genre=genre, game_id=game_id, view_mode=view_mode)
        for ts_ms, arr in samples
    ]

    # Detect terminal victory/defeat banners across the full timeline before dropping non-gameplay tails.
    victory_hits = [d for d in raw_decisions if d.scene_label == "victory_banner"]
    defeat_hits = [d for d in raw_decisions if d.scene_label == "defeat_banner"]
    detected_outcome: str | None = None
    outcome_evidence: list[str] = []
    if len(victory_hits) >= 1:
        detected_outcome = "win"
        outcome_evidence.append(f"victory_banner_frames={len(victory_hits)}@ts={victory_hits[0].ts_ms}ms")
    elif len(defeat_hits) >= 1:
        detected_outcome = "loss"
        outcome_evidence.append(f"defeat_banner_frames={len(defeat_hits)}@ts={defeat_hits[0].ts_ms}ms")

    # Temporal majority smoothing so 1-frame spell flashes don't fracture continuous gameplay.
    n = len(raw_decisions)
    half = max(0, int(smooth_window) // 2)
    smoothed_flags: list[bool] = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        votes = sum(1 for j in range(lo, hi) if raw_decisions[j].is_gameplay)
        smoothed_flags.append(votes > (hi - lo) / 2.0)

    # Identify contiguous True segments and enforce minimum duration (clamped for tiny test videos).
    total_span_ms = max(0, samples[-1][0] - samples[0][0])
    eff_min_ms = int(round(max(0.0, float(min_segment_sec)) * 1000.0))
    if total_span_ms < eff_min_ms:
        eff_min_ms = 0

    kept_mask = [False] * n
    kept_segments_ms: list[tuple[int, int]] = []
    seg_start: int | None = None
    for i in range(n + 1):
        flag = smoothed_flags[i] if i < n else False
        if flag and seg_start is None:
            seg_start = i
        elif not flag and seg_start is not None:
            seg_end = i - 1
            dur_ms = samples[seg_end][0] - samples[seg_start][0]
            if dur_ms >= eff_min_ms or (seg_end - seg_start + 1 >= 3 and eff_min_ms == 0):
                for k in range(seg_start, seg_end + 1):
                    kept_mask[k] = True
                kept_segments_ms.append((int(samples[seg_start][0]), int(samples[seg_end][0])))
            seg_start = None

    # For Hearthstone / card games without explicit text victory banner, run terminal hero-shatter detector!
    gid_low = str(game_id or "").strip().lower()
    if detected_outcome is None and ("hearthstone" in gid_low or (genre == "card" and view_mode == "tournament_ob")):
        hs_out, hs_ev = detect_hearthstone_terminal_outcome(samples, kept_mask)
        if hs_out is not None:
            detected_outcome = hs_out
            outcome_evidence.extend(hs_ev)

    kept_samples: list[tuple[int, np.ndarray]] = []
    final_decisions: list[FrameSceneDecision] = []
    drop_reasons: dict[str, int] = {}
    for idx, (sample, dec) in enumerate(zip(samples, raw_decisions)):
        if kept_mask[idx]:
            kept_samples.append(sample)
            final_decisions.append(
                FrameSceneDecision(
                    ts_ms=dec.ts_ms,
                    is_gameplay=True,
                    scene_label="gameplay",
                    confidence=dec.confidence,
                    reasons=dec.reasons,
                    metrics=dec.metrics,
                )
            )
        else:
            lbl = dec.scene_label if not dec.is_gameplay else "short_fragment_dropped"
            drop_reasons[lbl] = drop_reasons.get(lbl, 0) + 1
            final_decisions.append(
                FrameSceneDecision(
                    ts_ms=dec.ts_ms,
                    is_gameplay=False,
                    scene_label=lbl,
                    confidence=dec.confidence,
                    reasons=dec.reasons if not dec.is_gameplay else [*dec.reasons, "short_fragment_dropped"],
                    metrics=dec.metrics,
                )
            )

    summary = SceneGateSummary(
        total_frames=n,
        kept_frames=len(kept_samples),
        dropped_frames=n - len(kept_samples),
        kept_ratio=round(len(kept_samples) / float(n), 4),
        drop_reasons=drop_reasons,
        kept_segments_ms=kept_segments_ms,
        detected_outcome=detected_outcome,
        outcome_evidence=outcome_evidence,
    )
    return kept_samples, final_decisions, summary
