"""
Step 2: build the empty-tank picture, and find what differs from it (the fish).

Not run on its own. Make the picture with V2/tools/build_background.py, then from the repo root:
    from V2.pipeline import background_subtraction
    foreground = background_subtraction.subtract_background(cleaned, empty_tank, tank_mask, cfg)

The picture is fixed: one that kept updating would slowly absorb resting fish. It is the median
of many frames, so a fish that stays in one place for over half of them ends up in the picture.

Each pixel is compared with the empty tank in three ways: yellowness, brightness and redness.
Together they separate fish from shadows, which are dark but as yellow as the floor. The three
become one fish score from 0 to 1, using fixed weights that were set from 3 frames labelled by eye.
Set them again if the water, light or camera changes.
"""

from __future__ import annotations

from typing import Iterable

import cv2
import numpy as np

DEFAULTS = {
    "match_brightness": True,  # when building the picture, undo camera auto-exposure first
    "floor_yellowness": 0.08,  # search only where the empty tank is at least this yellow. Leaves out the
                               # net, the rim and steady glare, where fish can't be told apart
    "threshold": 0.6,          # fish score (0-1) a pixel needs. Higher = fewer false fish, more missed
    "open": 9,                 # px. Removes specks, bubbles and spurs thinner than this. 0 = off
    "min_area": 800,           # px. Drops blobs smaller than this
    # Fish score weights, in the order of score_terms().
    "weights": [-1.372, 4.138, -1.908, 0.948, 1.832, -1.676, 3.369, 2.202, -1.955, 0.054],
}


def settings(cfg: dict | None) -> dict:
    """The `background` settings, with defaults for anything left out."""
    return {**DEFAULTS, **(cfg or {})}


def brightness_gain(frame: np.ndarray, reference: np.ndarray) -> float:
    """How many times brighter `frame` is than `reference`. The median ignores fish and glare."""
    usable = (reference > 20) & (reference < 235) & (frame > 0) & (frame < 250)
    if not usable.any():
        return 1.0
    return float(np.median(frame[usable].astype(np.float32) / reference[usable]))


def _match(frame: np.ndarray, reference: np.ndarray) -> np.ndarray:
    return cv2.convertScaleAbs(frame, alpha=1.0 / brightness_gain(frame, reference))


def _median(frames: np.ndarray) -> np.ndarray:
    """Median over frames, a band of rows at a time to keep memory low."""
    out = np.empty(frames.shape[1:], np.uint8)
    for top in range(0, out.shape[0], 64):
        out[top:top + 64] = np.median(frames[:, top:top + 64], axis=0)
    return out


def build_background(cleaned_frames: Iterable[np.ndarray], cfg: dict | None = None) -> np.ndarray:
    """Median of cleaned frames spread over a recording. Returns uint8, the same shape as a frame."""
    frames = np.stack(list(cleaned_frames))
    background = _median(frames)
    if settings(cfg)["match_brightness"]:
        # The first median is the brightness reference that every frame is matched to.
        for i, frame in enumerate(frames):
            frames[i] = _match(frame, background)
        background = _median(frames)
    return background


def _colour(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Yellowness, redness (both as a share of brightness, so shadows barely change them), brightness."""
    blue, green, red = cv2.split(cv2.GaussianBlur(bgr, (0, 0), 2.2).astype(np.float32))
    total = blue + green + red + 15  # 15 keeps near-black pixels from giving wild values
    return ((green + red) / 2 - blue) / total, (red - green) / total, total


def compare(cleaned: np.ndarray, background: np.ndarray, tank_mask: np.ndarray,
            floor_yellowness: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Compare a cleaned frame with the empty tank. Returns (floor, difference): the bool HxW area that
    is searched, and float32 Nx3 (less yellow, brighter, redder) for each floor pixel.
    """
    empty_yellow, empty_red, empty_bright = _colour(background)
    floor = (empty_yellow >= floor_yellowness) & (tank_mask > 0)
    yellow, red, bright = _colour(cleaned)
    difference = np.stack([empty_yellow[floor] - yellow[floor],
                           np.log(bright[floor] / empty_bright[floor]),
                           red[floor] - empty_red[floor]], axis=1)
    if len(difference):
        # Most of the floor is empty, so its median change is the camera's exposure and white balance.
        difference -= np.median(difference, axis=0)
    return floor, difference


def score_terms(difference: np.ndarray) -> np.ndarray:
    """Nx10: 1, y, b, r, y*y, y*b, y*r, b*b, b*r, r*r. Squares let both pale and dark pixels count."""
    y, b, r = difference[:, 0] * 5, difference[:, 1], difference[:, 2] * 5  # similar ranges
    return np.stack([np.ones_like(y), y, b, r, y * y, y * b, y * r, b * b, b * r, r * r], axis=1)


def _tank_box(tank_mask: np.ndarray) -> tuple[slice, slice]:
    x, y, width, height = cv2.boundingRect(tank_mask)
    return slice(y, y + height), slice(x, x + width)


def subtract_background(cleaned: np.ndarray, background: np.ndarray, tank_mask: np.ndarray,
                        cfg: dict | None = None) -> np.ndarray:
    """Mask (uint8 HxW, 0 or 255) of fish: floor pixels whose colour differs from the empty tank."""
    if cleaned.ndim != 3 or cleaned.shape != background.shape:
        raise ValueError(f"Frame is {cleaned.shape} but the empty-tank picture is {background.shape}. Both "
                         "must be colour. Build the picture from the same camera and eye.")
    s = settings(cfg)
    found = np.zeros(tank_mask.shape, np.uint8)
    box = _tank_box(tank_mask)  # only the tank, for speed
    floor, difference = compare(cleaned[box], background[box], tank_mask[box], s["floor_yellowness"])
    score = np.zeros(floor.shape, np.float32)
    score[floor] = 1 / (1 + np.exp(-score_terms(difference) @ np.asarray(s["weights"], np.float32)))
    fish = ((cv2.GaussianBlur(score, (5, 5), 0) > s["threshold"]) & floor).astype(np.uint8) * 255
    if s["open"]:
        size = int(s["open"])
        disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        fish = cv2.morphologyEx(fish, cv2.MORPH_OPEN, disc)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(fish, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= s["min_area"]
    keep[0] = False  # label 0 is everything that isn't fish
    found[box] = keep[labels].astype(np.uint8) * 255
    return found
