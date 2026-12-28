"""
Step 2: build the empty-tank picture, and find what differs from it (the fish).

Not run on its own. Make the picture with V2/tools/build_background.py, then from the repo root:
    from V2.pipeline import background
    foreground = background.subtract_background(cleaned, empty_tank, tank_mask, cfg)

The picture is fixed: one that kept updating would slowly absorb resting fish. It is the median
of many frames, so a fish that stays in one place for over half of them ends up in the picture.
"""

from __future__ import annotations

from typing import Iterable

import cv2
import numpy as np

DEFAULTS = {
    "match_brightness": True,  # undo camera auto-exposure and white balance before comparing
    "direction": "below",      # below = fish are less yellow than the floor. both = use with clean.channel gray
    "blur": 9,                 # px, odd. Smooths sensor and compression noise. 0 = off
    "threshold": 22,           # levels (0-255) a pixel must differ from the empty tank
    "open": 7,                 # px. Removes specks and net lines thinner than this. 0 = off
    "close": 7,                # px. Fills gaps inside a fish narrower than this. 0 = off
    "min_area": 500,           # px. Drops blobs smaller than this
}


def settings(cfg: dict | None) -> dict:
    """The `background` settings, with defaults for anything left out."""
    return {**DEFAULTS, **(cfg or {})}


def brightness_gain(frame: np.ndarray, reference: np.ndarray, mask: np.ndarray | None = None) -> float:
    """How many times higher `frame` is than `reference`. The median ignores fish and glare."""
    usable = (reference > 20) & (reference < 235) & (frame > 0) & (frame < 250)
    if mask is not None:
        usable &= mask > 0
    if not usable.any():
        return 1.0
    return float(np.median(frame[usable].astype(np.float32) / reference[usable]))


def _match(frame: np.ndarray, reference: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    return cv2.convertScaleAbs(frame, alpha=1.0 / brightness_gain(frame, reference, mask))


def _median(frames: np.ndarray) -> np.ndarray:
    """Median over frames, a band of rows at a time to keep memory low."""
    out = np.empty(frames.shape[1:], np.uint8)
    for top in range(0, out.shape[0], 64):
        out[top:top + 64] = np.median(frames[:, top:top + 64], axis=0)
    return out


def build_background(cleaned_frames: Iterable[np.ndarray], cfg: dict | None = None) -> np.ndarray:
    """Median of cleaned frames spread over a recording. Returns uint8 HxW."""
    frames = np.stack(list(cleaned_frames))
    background = _median(frames)
    if settings(cfg)["match_brightness"]:
        # The first median is the brightness reference that every frame is matched to.
        for i, frame in enumerate(frames):
            frames[i] = _match(frame, background)
        background = _median(frames)
    return background


def _disc(size: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def subtract_background(cleaned: np.ndarray, background: np.ndarray, tank_mask: np.ndarray,
                        cfg: dict | None = None) -> np.ndarray:
    """Mask (uint8, 0 or 255) of pixels that differ from the empty tank."""
    if cleaned.shape != background.shape:
        raise ValueError(f"Frame is {cleaned.shape} but the empty-tank picture is {background.shape}. "
                         "Build the picture from the same camera and eye.")
    s = settings(cfg)
    if s["match_brightness"]:
        cleaned = _match(cleaned, background, tank_mask)
    if s["blur"]:
        size = (int(s["blur"]), int(s["blur"]))
        cleaned, background = cv2.GaussianBlur(cleaned, size, 0), cv2.GaussianBlur(background, size, 0)
    if s["direction"] == "below":
        difference = cv2.subtract(background, cleaned)  # stops at 0, so higher pixels don't count
    elif s["direction"] == "both":
        difference = cv2.absdiff(cleaned, background)
    else:
        raise ValueError(f"background.direction must be below or both, not {s['direction']!r}")
    found = (difference > s["threshold"]).astype(np.uint8) * 255
    found = cv2.bitwise_and(found, tank_mask)
    if s["open"]:
        found = cv2.morphologyEx(found, cv2.MORPH_OPEN, _disc(int(s["open"])))
    if s["close"]:
        found = cv2.morphologyEx(found, cv2.MORPH_CLOSE, _disc(int(s["close"])))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(found, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= s["min_area"]
    keep[0] = False  # label 0 is everything that isn't fish
    return cv2.bitwise_and(keep[labels].astype(np.uint8) * 255, tank_mask)
