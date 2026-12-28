"""
Step 2: build the empty-tank picture, and find what differs from it (the fish).

Not run on its own. Make the picture with V2/tools/build_background.py, then from the repo root:
    from V2.pipeline import background
    foreground = background.subtract_background(cleaned, empty_tank, tank_mask, cfg)

The picture is fixed: one that kept updating would slowly absorb resting fish. It is the median
of many frames, so a fish that stays in one place for over half of them ends up in the picture.

Each pixel is compared with the empty tank in yellowness, brightness and redness, both on its own and
together with the pixels around it. The surroundings matter: a dark fish and a shadow can have the same
colour, but differ in outline and in how they stand out. A small neural network turns this into a fish
score from 0 to 1. It is trained on hand-labelled frames by V2/tools/fish_labels.py and stored in
V2/configs/fish_model.json. Train it again if the water, light or camera changes.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

DEFAULTS = {
    "match_brightness": True,  # when building the picture, undo camera auto-exposure first
    "floor_yellowness": 0.08,  # search only where the empty tank is at least this yellow. Leaves out the
                               # net, the rim and steady glare, where fish can't be told apart
    "threshold": 0.7,          # fish score (0-1) a pixel needs. Higher = fewer false fish, more missed
    "open": 9,                 # px. Removes specks, bubbles and spurs thinner than this. 0 = off
    "min_area": 800,           # px. Drops blobs smaller than this
    "model": str(Path(__file__).resolve().parents[1] / "configs" / "fish_model.json"),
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


def _blur(image: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(image, (0, 0), sigma)


def _wide_blur(image: np.ndarray, sigma: float) -> np.ndarray:
    """The same as _blur, worked out at quarter size for speed."""
    small = cv2.resize(image, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    return cv2.resize(_blur(small, sigma / 4), image.shape[::-1], interpolation=cv2.INTER_LINEAR)


def _edges(image: np.ndarray) -> np.ndarray:
    """How strong the outlines near each pixel are."""
    smooth = _blur(image, 1.5)
    return _blur(cv2.magnitude(cv2.Sobel(smooth, cv2.CV_32F, 1, 0), cv2.Sobel(smooth, cv2.CV_32F, 0, 1)), 3)


def compare(cleaned: np.ndarray, background: np.ndarray, tank_mask: np.ndarray,
            floor_yellowness: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Compare a cleaned frame with the empty tank. Returns (floor, features): the bool HxW area that is
    searched, and float32 NxF with one row per floor pixel.
    """
    empty_yellow, empty_red, empty_bright = _colour(background)
    floor = (empty_yellow >= floor_yellowness) & (tank_mask > 0)
    yellow, red, bright = _colour(cleaned)
    # Less yellow, brighter and redder than the empty tank.
    changes = [empty_yellow - yellow, np.log(bright / empty_bright), red - empty_red]
    if floor.any():
        # Most of the floor is empty, so its median change is the camera's exposure and white balance.
        changes = [np.where(floor, change - np.median(change[floor]), 0).astype(np.float32)
                   for change in changes]
    less_yellow, brighter, _ = changes
    floor_nearby = _wide_blur(floor.astype(np.float32), 24) + 0.05
    features = [
        *changes,                                                         # this pixel
        *(_blur(change, 7) for change in changes),                        # about one fish width around it
        *(change - _wide_blur(change, 24) / floor_nearby for change in changes),  # against its surroundings
        _edges(brighter), _edges(less_yellow),
        np.sqrt(np.maximum(_blur(brighter * brighter, 3) - _blur(brighter, 3) ** 2, 0)),  # texture
    ]
    return floor, np.stack([feature[floor] for feature in features], axis=1)


@lru_cache(maxsize=4)
def load_model(path: str) -> dict[str, np.ndarray]:
    stored = json.loads(Path(path).read_text(encoding="utf-8"))
    return {name: np.asarray(stored[name], np.float32) for name in ("mean", "spread", "hidden", "output")}


def fish_score(features: np.ndarray, model: dict[str, np.ndarray]) -> np.ndarray:
    """Score 0-1 for each row. One hidden layer; the last row of each weight table is the offset."""
    x = np.clip((features - model["mean"]) / model["spread"], -5, 5)
    x = np.maximum(x @ model["hidden"][:-1] + model["hidden"][-1], 0)
    return 1 / (1 + np.exp(-(x @ model["output"][:-1] + model["output"][-1])))


def _tank_box(tank_mask: np.ndarray) -> tuple[slice, slice]:
    x, y, width, height = cv2.boundingRect(tank_mask)
    return slice(y, y + height), slice(x, x + width)


def subtract_background(cleaned: np.ndarray, background: np.ndarray, tank_mask: np.ndarray,
                        cfg: dict | None = None) -> np.ndarray:
    """Mask (uint8 HxW, 0 or 255) of fish: floor pixels that differ from the empty tank the way fish do."""
    if cleaned.ndim != 3 or cleaned.shape != background.shape:
        raise ValueError(f"Frame is {cleaned.shape} but the empty-tank picture is {background.shape}. Both "
                         "must be colour. Build the picture from the same camera and eye.")
    s = settings(cfg)
    found = np.zeros(tank_mask.shape, np.uint8)
    box = _tank_box(tank_mask)  # only the tank, for speed
    floor, features = compare(cleaned[box], background[box], tank_mask[box], s["floor_yellowness"])
    score = np.zeros(floor.shape, np.float32)
    model = s["model"] if isinstance(s["model"], dict) else load_model(str(s["model"]))
    score[floor] = fish_score(features, model)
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
