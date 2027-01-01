"""
Heat map for one frame: glows brightest along the middle of each fish.

Each foreground pixel is scored by its distance from the edge of its blob, then the scores are
smoothed. Two touching fish show up as two bright areas with a dimmer neck between them, which
isolate.py uses to split them. This is a map of one frame, not of where fish spend time.

Scores are scaled per blob, so the brightest pixel of every blob is 1.0. A thin fish is then as
bright as a wide one, but brightness can't be compared between blobs.

How to run: not a program. From the repo root:
    from V2.pipeline import heatmap
    heat = heatmap.make_heatmap(fg_mask, cfg)     # cfg = the `heatmap:` section of filter_settings
"""

from __future__ import annotations

import cv2
import numpy as np

DEFAULTS = {
    "max_hole_px": 150,    # fill holes up to this area; a hole inside a fish would look like an edge
    "smooth_sigma": 2.0,   # blur in pixels; higher = fewer false splits, but thin necks fade
}


def fill_small_holes(mask: np.ndarray, max_hole_px: int) -> np.ndarray:
    """Fill enclosed background areas up to max_hole_px. Larger gaps between fish stay open."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.bitwise_not(mask), connectivity=4)
    fill = stats[:, cv2.CC_STAT_AREA] <= max_hole_px
    # Background touching the frame edge is open water, however small the piece.
    h, w = mask.shape
    x, y, bw, bh = (stats[:, i] for i in range(4))
    fill &= (x > 0) & (y > 0) & (x + bw < w) & (y + bh < h)
    fill[0] = False  # label 0 is the foreground here
    out = mask.copy()
    out[fill[labels]] = 255
    return out


def make_heatmap(fg_mask: np.ndarray, cfg: dict | None = None) -> np.ndarray:
    """fg_mask: uint8 HxW, 0 or 255. Returns float32 HxW from 0 to 1, and 0 on the background."""
    cfg = {**DEFAULTS, **(cfg or {})}
    if fg_mask.ndim != 2 or fg_mask.dtype != np.uint8:
        raise ValueError(f"fg_mask must be uint8 HxW, got {fg_mask.dtype} {fg_mask.shape}")
    mask = np.where(fg_mask > 0, 255, 0).astype(np.uint8)
    mask = fill_small_holes(mask, int(cfg["max_hole_px"]))

    heat = cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    if cfg["smooth_sigma"] > 0:
        heat = cv2.GaussianBlur(heat, (0, 0), float(cfg["smooth_sigma"]))
    heat[mask == 0] = 0

    n, labels = cv2.connectedComponents(mask, connectivity=8)
    ys, xs = np.nonzero(mask)
    blob, score = labels[ys, xs], heat[ys, xs]
    peak = np.zeros(n, np.float32)
    np.maximum.at(peak, blob, score)
    heat[ys, xs] = score / peak[blob]
    return heat
