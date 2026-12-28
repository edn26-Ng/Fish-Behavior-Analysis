"""
Step 1: clean a raw left-eye frame. Reduces glare, turns it into one channel where fish stand out
from the floor, and blacks out everything outside the tank.

Not run on its own. Used by V2/tools/build_background.py and V2/tools/isolate_fish.py, from the repo root:
    from V2.pipeline import clean
    cleaned, tank_mask = clean.clean_frame(raw_bgr, cfg, window)

Glare flickers from frame to frame and fish don't, so inside glare each pixel takes its darkest
value over a few neighbouring frames. White water that never flickers stays white.
The glare method and the default settings are copied from V1 (deglare.py, preprocess.py, pipeline.yaml).

The channel is how yellow a pixel is for its brightness. The floor is yellow, and so is a shadow on
it, but dark and pale fish are both close to colourless. Brightness alone marks shadows as fish.
"""

from __future__ import annotations

import cv2
import numpy as np

DEFAULTS = {
    # yellowness = fish are less yellow than the floor and its shadows. gray = brightness only, for
    # footage without colour. Build a new empty-tank picture after changing this.
    "channel": "yellowness",
    # Circle around the water in left-eye pixels, measured on Nov 23 tank1. Re-measure if the camera moves.
    "tank_mask": {"enabled": True, "center": [935, 520], "radius": 500},
    # Glare = brightness >= v_min and colour saturation <= s_max. window = frames, including this one.
    "deglare": {"enabled": True, "window": 5, "v_min": 190, "s_max": 70},
}


def settings(cfg: dict | None) -> dict:
    """The `clean` settings, with defaults for anything left out."""
    cfg = cfg or {}
    merged = {"channel": cfg.get("channel") or DEFAULTS["channel"]}
    for name in ("tank_mask", "deglare"):
        merged[name] = {**DEFAULTS[name], **(cfg.get(name) or {})}
    return merged


def left_eye(stereo_bgr: np.ndarray) -> np.ndarray:
    """Left half of a side-by-side stereo frame."""
    return stereo_bgr[:, : stereo_bgr.shape[1] // 2]


def make_tank_mask(shape: tuple[int, int], cfg: dict | None = None) -> np.ndarray:
    """255 inside the tank circle, 0 outside. All 255 when the tank mask is disabled."""
    circle = settings(cfg)["tank_mask"]
    if not circle["enabled"]:
        return np.full(shape, 255, np.uint8)
    mask = np.zeros(shape, np.uint8)
    cx, cy = (int(v) for v in circle["center"])
    cv2.circle(mask, (cx, cy), int(circle["radius"]), 255, -1)
    return mask


def _glare_weight(bright_bgr: np.ndarray, v_min: int, s_max: int) -> np.ndarray:
    """0..1 weight of glare. Worked out at half size for speed, with soft edges."""
    small = cv2.resize(bright_bgr, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    glare = ((hsv[..., 2] >= v_min) & (hsv[..., 1] <= s_max)).astype(np.uint8) * 255
    glare = cv2.dilate(glare, np.ones((5, 5), np.uint8))
    glare = cv2.GaussianBlur(glare, (0, 0), 3)
    height, width = bright_bgr.shape[:2]
    glare = cv2.resize(glare, (width, height), interpolation=cv2.INTER_LINEAR)
    return (glare.astype(np.float32) / 255.0)[..., None]


def reduce_glare(raw_bgr: np.ndarray, window: list[np.ndarray], v_min: int, s_max: int) -> np.ndarray:
    """Replace glare in raw_bgr with the darkest value seen across `window`."""
    brightest = darkest = window[0]
    for frame in window[1:]:
        brightest, darkest = cv2.max(brightest, frame), cv2.min(darkest, frame)
    weight = _glare_weight(brightest, v_min, s_max)
    return (weight * darkest + (1.0 - weight) * raw_bgr).astype(np.uint8)


def yellowness(bgr: np.ndarray) -> np.ndarray:
    """uint8, 80 = no colour, higher = yellower. Divided by brightness, so shadows barely change it."""
    blue, green, red = (channel.astype(np.float32) for channel in cv2.split(bgr))
    share = ((green + red) / 2 - blue) / (blue + green + red + 1)
    return np.clip(80 + 350 * share, 0, 255).astype(np.uint8)


def to_channel(bgr: np.ndarray, channel: str) -> np.ndarray:
    if channel == "yellowness":
        return yellowness(bgr)
    if channel == "gray":
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    raise ValueError(f"clean.channel must be yellowness or gray, not {channel!r}")


def clean_frame(raw_bgr: np.ndarray, cfg: dict | None = None,
                window: list[np.ndarray] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """
    raw_bgr: one left-eye frame. window: the raw left-eye frames around it, raw_bgr included.
    Glare removal needs at least two frames, so it is skipped when window is missing or has one.
    Returns (cleaned, tank_mask), both uint8 HxW. cleaned is one channel, 0 outside the tank.
    """
    s = settings(cfg)
    glare = s["deglare"]
    frame = raw_bgr
    if glare["enabled"] and window is not None and len(window) > 1:
        frame = reduce_glare(raw_bgr, window, int(glare["v_min"]), int(glare["s_max"]))
    tank_mask = make_tank_mask(raw_bgr.shape[:2], cfg)
    return cv2.bitwise_and(to_channel(frame, s["channel"]), tank_mask), tank_mask
