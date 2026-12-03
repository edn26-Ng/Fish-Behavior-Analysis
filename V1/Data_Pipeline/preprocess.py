"""
Preprocessing for the fish-behavior pipeline: frame in -> cleaned frame out,
before the detector. Returns the crop offset so boxes can be logged in
original-frame pixels.

Implemented:
  2. Tank mask (circle)   - pixels outside the tank go black (floor, rim, people → no false fish)
  3. Crop to mask         - optional; returns the real crop offset
Not yet (pass-through):
  1. Undistort / rectify  - for depth; detection works on raw frames
  4. CLAHE brightness     - enable only if testing shows it helps detection
  5. Denoise              - mainly for IR night footage
Training frames (extract_frames.py) and tracking (track_video.py) must use the SAME
preprocess settings, so set the tank mask before extracting the final labeling set.
"""

from __future__ import annotations

import cv2
import numpy as np

_mask_cache: dict[tuple, np.ndarray] = {}


def _circle_mask(shape: tuple[int, int], cx: int, cy: int, r: int) -> np.ndarray:
    key = (shape, cx, cy, r)
    if key not in _mask_cache:
        m = np.zeros(shape, np.uint8)
        cv2.circle(m, (cx, cy), r, 255, -1)
        _mask_cache[key] = m
    return _mask_cache[key]


def preprocess(image: np.ndarray, cfg: dict | None) -> tuple[np.ndarray, tuple[int, int]]:
    """cfg = the pipeline config's `preprocess:` section. Returns (image, (x_offset, y_offset))."""
    cfg = cfg or {}
    tm = cfg.get("tank_mask") or {}
    if not (tm.get("enabled") and tm.get("center") and tm.get("radius")):
        return image, (0, 0)  # DEFAULT: mask off until center/radius are measured on a tank frame

    h, w = image.shape[:2]
    cx, cy = (int(v) for v in tm["center"])
    r = int(tm["radius"])
    image = cv2.bitwise_and(image, image, mask=_circle_mask((h, w), cx, cy, r))

    if cfg.get("crop_to_mask"):
        x0, y0 = max(cx - r, 0), max(cy - r, 0)
        x1, y1 = min(cx + r, w), min(cy + r, h)
        return image[y0:y1, x0:x1], (x0, y0)
    return image, (0, 0)
