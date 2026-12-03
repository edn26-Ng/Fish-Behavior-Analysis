"""
Temporal de-glare for surface reflections (ripples, inflow sparkle).

Glare flickers from frame to frame; fish don't. Inside bright, colourless (glare) areas each
pixel takes its DARKEST value over a short window of frames (default 5 = ±2 frames ≈ ±67 ms
at 30 fps). Sparkle disappears and the fish underneath show through. Outside glare the frame is
untouched, so normal fish are never smeared.

Limits: permanent white water (foam right under the inflow) does not flicker and stays white.
Pixels that are fully blown out in every frame of the window can't be recovered.

Tested on Nov 23 tank1 footage: clearly better than spatial contrast tricks (CLAHE /
highlight compression made glare harsher). Must be applied identically to labeling frames
(extract_frames.py) and tracking (track_video.py): both read pipeline.yaml preprocess.deglare.
"""

from __future__ import annotations

from collections import deque
from typing import Callable, Iterable, Iterator, TypeVar

import cv2
import numpy as np

T = TypeVar("T")


def glare_mask(bright_bgr: np.ndarray, v_min: int = 190, s_max: int = 70) -> np.ndarray:
    """Soft 0..1 mask of glare: bright (V >= v_min) and nearly colourless (S <= s_max).
    Computed at half size for speed, then smoothed so edges blend."""
    small = cv2.resize(bright_bgr, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 2] >= v_min) & (hsv[..., 1] <= s_max)).astype(np.uint8) * 255
    m = cv2.dilate(m, np.ones((5, 5), np.uint8))
    m = cv2.GaussianBlur(m, (0, 0), 3)
    m = cv2.resize(m, (bright_bgr.shape[1], bright_bgr.shape[0]), interpolation=cv2.INTER_LINEAR)
    return (m.astype(np.float32) / 255.0)[..., None]


def deglare(window: list[np.ndarray], center: int, v_min: int = 190, s_max: int = 70) -> np.ndarray:
    """De-glare window[center] using all frames in `window` (same size, BGR uint8)."""
    cur = window[center]
    if len(window) < 2:
        return cur
    brightest, darkest = window[0], window[0]
    for im in window[1:]:  # pairwise cv2 min/max (no big stacked array)
        brightest, darkest = cv2.max(brightest, im), cv2.min(darkest, im)
    m = glare_mask(brightest, v_min, s_max)  # glare anywhere in the window
    out = m * darkest.astype(np.float32) + (1.0 - m) * cur.astype(np.float32)
    return out.astype(np.uint8)


def deglare_stream(items: Iterable[T], cfg: dict | None, get_image: Callable[[T], np.ndarray],
                   set_image: Callable[[T, np.ndarray], T]) -> Iterator[T]:
    """Centered sliding window over a stream (e.g. Frame objects). Yields every item once, in
    order, with its image de-glared. Pass-through when cfg is missing or disabled."""
    cfg = cfg or {}
    if not cfg.get("enabled"):
        yield from items
        return
    n = max(1, int(cfg.get("window", 5)))
    half = n // 2
    v_min, s_max = int(cfg.get("v_min", 190)), int(cfg.get("s_max", 70))
    buf: deque[T] = deque()
    emitted = 0  # how many items of `buf` history have been yielded
    for item in items:
        buf.append(item)
        if len(buf) > n:
            buf.popleft()
            emitted -= 1
        # buf holds up to n items; emit the one that now has `half` frames after it
        while emitted < len(buf) - half:
            imgs = [get_image(x) for x in buf]
            yield set_image(buf[emitted], deglare(imgs, emitted, v_min, s_max))
            emitted += 1
    while emitted < len(buf):  # end of stream: fewer frames after the last few
        imgs = [get_image(x) for x in buf]
        yield set_image(buf[emitted], deglare(imgs, emitted, v_min, s_max))
        emitted += 1
