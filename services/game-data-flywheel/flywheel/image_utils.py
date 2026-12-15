"""Image resizing, frame health checks, screen diffing, and localized change detection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image


def load_rgb_array(src: Path | str | np.ndarray | Image.Image) -> np.ndarray:
    """Load an image source into an RGB uint8 numpy array."""
    if isinstance(src, np.ndarray):
        if src.ndim == 2:
            return np.stack([src, src, src], axis=-1)
        return src
    if isinstance(src, Image.Image):
        return np.asarray(src.convert("RGB"), dtype=np.uint8)
    with Image.open(src) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def resize_and_save_jpeg(
    src: Path | str | np.ndarray | Image.Image,
    out_path: Path,
    *,
    max_side: int = 672,
    quality: int = 88,
    bgr: bool = False,
) -> tuple[int, int]:
    """Resize image preserving aspect ratio (no upscale) and save as JPEG."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(src, np.ndarray):
        arr = src[:, :, ::-1] if bgr and src.ndim == 3 else src
        img = Image.fromarray(arr).convert("RGB")
    elif isinstance(src, Image.Image):
        img = src.convert("RGB")
    else:
        with Image.open(src) as opened:
            img = opened.convert("RGB")

    w, h = img.size
    longest = max(w, h)
    if longest > max_side > 0:
        scale = max_side / float(longest)
        new_w = max(1, round(w * scale))
        new_h = max(1, round(h * scale))
        img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    img.save(out_path, format="JPEG", quality=quality, optimize=True)
    return img.size


def compute_screen_diff(
    img_a: Path | str | np.ndarray | Image.Image,
    img_b: Path | str | np.ndarray | Image.Image,
) -> float:
    """Compute normalized [0.0, 1.0] visual difference between two frames."""
    arr_a = load_rgb_array(img_a)
    arr_b = load_rgb_array(img_b)

    small_a = cv2.resize(arr_a, (160, 90), interpolation=cv2.INTER_AREA)
    small_b = cv2.resize(arr_b, (160, 90), interpolation=cv2.INTER_AREA)

    gray_a = cv2.cvtColor(small_a, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gray_b = cv2.cvtColor(small_b, cv2.COLOR_RGB2GRAY).astype(np.float32)
    mad = float(np.mean(np.abs(gray_a - gray_b)) / 255.0)

    # Blend with HSV hue/value histogram correlation distance to catch UI tint/palette shifts.
    hsv_a = cv2.cvtColor(small_a, cv2.COLOR_RGB2HSV)
    hsv_b = cv2.cvtColor(small_b, cv2.COLOR_RGB2HSV)
    hist_a = cv2.calcHist([hsv_a], [0, 1], None, [16, 16], [0, 180, 0, 256])
    hist_b = cv2.calcHist([hsv_b], [0, 1], None, [16, 16], [0, 180, 0, 256])
    cv2.normalize(hist_a, hist_a, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
    cv2.normalize(hist_b, hist_b, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
    hist_dist = float(cv2.compareHist(hist_a, hist_b, cv2.HISTCMP_BHATTACHARYYA))

    score = 0.75 * mad + 0.25 * max(0.0, min(1.0, hist_dist))
    return round(max(0.0, min(1.0, score)), 6)


def is_frame_healthy(path: Path | str) -> tuple[bool, str]:
    """Verify image exists, decodes cleanly, and is not all-black or blank solid color."""
    p = Path(path)
    if not p.is_file():
        return False, "missing_file"
    try:
        arr = load_rgb_array(p)
    except Exception as exc:  # noqa: BLE001
        return False, f"decode_error:{type(exc).__name__}"
    if arr.size == 0 or arr.ndim != 3:
        return False, "empty_image"
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    mean_val = float(np.mean(gray))
    std_val = float(max(np.std(arr[:, :, ch]) for ch in range(3)))
    if mean_val < 3.0:
        return False, f"all_black(mean={mean_val:.2f})"
    if std_val < 2.0:
        return False, f"flat_frame(std={std_val:.2f})"
    return True, "ok"


def detect_change_bbox(
    img_a: Path | str | np.ndarray | Image.Image,
    img_b: Path | str | np.ndarray | Image.Image,
    *,
    threshold: int = 25,
) -> dict[str, Any] | None:
    """Detect localized pixel change bounding box & centroid normalized to [0, 1000]."""
    arr_a = load_rgb_array(img_a)
    arr_b = load_rgb_array(img_b)
    if arr_a.shape[:2] != arr_b.shape[:2]:
        arr_b = cv2.resize(arr_b, (arr_a.shape[1], arr_a.shape[0]), interpolation=cv2.INTER_AREA)

    h, w = arr_a.shape[:2]
    gray_a = cv2.cvtColor(arr_a, cv2.COLOR_RGB2GRAY)
    gray_b = cv2.cvtColor(arr_b, cv2.COLOR_RGB2GRAY)
    diff = cv2.absdiff(gray_a, gray_b)
    _, mask = cv2.threshold(diff, threshold, 255, cv2.THRESH_BINARY)

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    changed_pixels = int(np.count_nonzero(mask))
    total_pixels = int(h * w)
    if changed_pixels == 0 or total_pixels == 0:
        return None

    # Find largest connected contour to ignore tiny cursor noise when estimating target box.
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    x, y, bw, bh = cv2.boundingRect(largest)
    if bw <= 0 or bh <= 0:
        return None

    moments = cv2.moments(largest)
    if moments["m00"] > 0:
        cx_px = moments["m10"] / moments["m00"]
        cy_px = moments["m01"] / moments["m00"]
    else:
        cx_px = x + bw / 2.0
        cy_px = y + bh / 2.0

    def norm_x(px: float) -> int:
        return max(0, min(1000, round((px / w) * 1000.0)))

    def norm_y(py: float) -> int:
        return max(0, min(1000, round((py / h) * 1000.0)))

    return {
        "bbox": [norm_x(x), norm_y(y), norm_x(x + bw), norm_y(y + bh)],
        "centroid": (norm_x(cx_px), norm_y(cy_px)),
        "changed_area_ratio": round(changed_pixels / float(total_pixels), 6),
        "largest_area_ratio": round(cv2.contourArea(largest) / float(total_pixels), 6),
    }
