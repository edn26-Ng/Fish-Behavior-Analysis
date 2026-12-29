"""
Split the foreground of one frame into single fish, and flag clumps that can't be split.

1. Watershed: every pixel climbs the heat map to its nearest peak, giving one part per peak.
2. Merge: a long fish has several small peaks. Two parts are joined again unless the heat drops
   clearly between them (split_ratio). A cut is also undone if one side is too small to be a fish
   (a tail, for example) or if both sides together still have the size and shape of one fish.
3. Flag: a part much larger than one fish, or fairly large with a ragged shape, is a clump.
   A blob bigger than max_fish_per_blob fish is not split at all: the whole blob is one clump.

The watershed is written here because cv2.watershed follows differences between neighbouring
pixels rather than height, so it does not cut at the dimmest point between two fish.

Limits: fish lying side by side or crossing have no neck between them, so they come out as one
clump, or as one fish if they overlap almost completely.

How to run: not a program. From the repo root:
    from V2.pipeline import isolate
    detections = isolate.isolate_fish(fg_mask, heat, cfg)   # cfg = `isolate:` in filter_settings
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# Tuned by eye on 29 touching or oversized blobs from 10 real frames (tilapia, one 5-minute video).
# Re-check them if the camera height, fish size or background settings change.
DEFAULTS = {
    "fish_area_px": 2200,       # area of one clearly visible fish; the ratios below scale from it
    "min_area_ratio": 0.3,      # a blob smaller than this x fish_area_px is ignored as noise
    "min_part_ratio": 0.4,      # a split may not leave a part smaller than this x fish_area_px
    "split_ratio": 0.85,        # split where heat falls below this x the dimmer peak; higher = more splits
    "whole_solidity": 0.7,      # undo a split if both halves together are fish-sized and this solid
    "clump_area_ratio": 1.7,    # larger than this x fish_area_px = clump
    "ragged_area_ratio": 1.3,   # larger than this AND ragged (below) = clump
    "min_solidity": 0.6,        # area / convex hull area; lower = more ragged
    "max_fish_per_blob": 8,     # blobs larger than this many fish are flagged whole, not split
}


@dataclass
class Detection:
    """One fish, or one clump of fish. Coordinates are full left-eye frame pixels."""

    bbox: tuple[int, int, int, int]   # x1, y1, x2, y2; x2 and y2 are exclusive
    center: tuple[float, float]       # x, y of the centroid
    area_px: int
    outline: np.ndarray               # OpenCV contour, N x 1 x 2 int32
    is_clump: bool


def _neighbour_pairs(shape: tuple[int, int]):
    """Slices that line up every pixel with its right, lower and two diagonal neighbours."""
    a, z, all_ = slice(None, -1), slice(1, None), slice(None)
    return [((all_, a), (all_, z)), ((a, all_), (z, all_)), ((a, a), (z, z)), ((a, z), (z, a))]


def _climb_to_peaks(heat: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Label each mask pixel with the flat index of the peak it reaches going uphill; -1 outside."""
    # Rank every pixel so equal heights have a fixed order and no pixel can loop.
    rank = np.empty(heat.size, np.int64)
    rank[np.argsort(np.where(mask, heat, -1).ravel(), kind="stable")] = np.arange(heat.size)
    index = np.arange(heat.size).reshape(heat.shape)
    rank = rank.reshape(heat.shape)
    best_rank, target = rank.copy(), index.copy()
    for p, q in _neighbour_pairs(heat.shape):
        for here, there in ((p, q), (q, p)):
            higher = mask[here] & mask[there] & (rank[there] > best_rank[here])
            best_rank[here][higher] = rank[there][higher]
            target[here][higher] = index[there][higher]
    target = target.ravel()
    while True:  # follow the uphill links, doubling the step each time
        further = target[target]
        if np.array_equal(further, target):
            break
        target = further
    return np.where(mask, target.reshape(heat.shape), -1)


def _saddles(heat: np.ndarray, parts: np.ndarray, n: int) -> dict[tuple[int, int], float]:
    """Highest heat at which each pair of touching parts meets."""
    saddles: dict[tuple[int, int], float] = {}
    for p, q in _neighbour_pairs(heat.shape):
        a, b = parts[p], parts[q]
        touch = (a != b) & (a >= 0) & (b >= 0)
        if not touch.any():
            continue
        a, b = a[touch], b[touch]
        level = np.minimum(heat[p][touch], heat[q][touch])
        keys = np.minimum(a, b).astype(np.int64) * n + np.maximum(a, b)
        unique, where = np.unique(keys, return_inverse=True)
        top = np.zeros(len(unique), np.float32)
        np.maximum.at(top, where, level)
        for key, value in zip(unique.tolist(), top.tolist()):
            pair = divmod(key, n)
            saddles[pair] = max(value, saddles.get(pair, 0.0))
    return saddles


def _solidity(part: np.ndarray) -> float:
    """Area divided by the area of the convex hull: near 1 for a smooth fish, low for a ragged clump."""
    ys, xs = np.nonzero(part)
    hull = np.zeros(part.shape, np.uint8)  # count pixels, so both areas are measured the same way
    cv2.fillConvexPoly(hull, cv2.convexHull(np.column_stack([xs, ys]).astype(np.int32)), 1)
    return len(xs) / int(hull.sum())


def _split_blob(heat: np.ndarray, mask: np.ndarray, cfg: dict) -> np.ndarray:
    """Return HxW part numbers (0, 1, ...) for one blob, -1 outside it."""
    split_ratio, whole_solidity = cfg["split_ratio"], cfg["whole_solidity"]
    min_part = cfg["min_part_ratio"] * cfg["fish_area_px"]
    max_whole = cfg["clump_area_ratio"] * cfg["fish_area_px"]
    peaks = _climb_to_peaks(heat, mask)
    ids, inverse = np.unique(peaks[mask], return_inverse=True)
    parts = np.full(mask.shape, -1, np.int64)
    parts[mask] = inverse
    n = len(ids)
    if n == 1:
        return parts

    height = heat.ravel()[ids].tolist()
    area = np.bincount(inverse, minlength=n).tolist()
    saddles = _saddles(heat, parts, n)
    group = list(range(n))

    def find(i: int) -> int:
        while group[i] != i:
            i = group[i]
        return i

    def join(i: int, j: int) -> None:
        group[j] = i
        height[i] = max(height[i], height[j])
        area[i] += area[j]

    ordered = sorted(saddles.items(), key=lambda item: -item[1])
    # First join peaks with no real dip between them, starting at the shallowest dip.
    for (a, b), level in ordered:
        a, b = find(a), find(b)
        if a != b and level >= split_ratio * min(height[a], height[b]):
            join(a, b)

    def is_one_fish(a: int, b: int) -> bool:
        """True if one side is too small to be a fish, or the two together still look like one."""
        if min(area[a], area[b]) < min_part:
            return True
        if area[a] + area[b] > max_whole:
            return False
        roots = np.array([find(i) for i in range(n)])
        both = np.zeros(mask.shape, bool)
        both[mask] = np.isin(roots, (a, b))[inverse]
        return _solidity(both) >= whole_solidity

    # Then undo cuts that went through a single fish, best connected first.
    changed = True
    while changed:
        changed = False
        for (a, b), _ in ordered:
            a, b = find(a), find(b)
            if a != b and is_one_fish(a, b):
                join(a, b)
                changed = True
                break

    roots = np.array([find(i) for i in range(n)])
    _, compact = np.unique(roots, return_inverse=True)
    parts[mask] = compact[inverse]
    return parts


def _describe(part: np.ndarray, x0: int, y0: int, cfg: dict, force_clump: bool) -> Detection:
    """Measure one part (a boolean crop whose top-left corner is at x0, y0 in the frame)."""
    image = part.astype(np.uint8)
    contours, _ = cv2.findContours(image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE, offset=(x0, y0))
    outline = max(contours, key=cv2.contourArea)
    ys, xs = np.nonzero(part)
    area = len(xs)
    size = area / cfg["fish_area_px"]
    ragged = size > cfg["ragged_area_ratio"] and _solidity(part) < cfg["min_solidity"]
    return Detection(
        bbox=(int(xs.min()) + x0, int(ys.min()) + y0, int(xs.max()) + x0 + 1, int(ys.max()) + y0 + 1),
        center=(float(xs.mean()) + x0, float(ys.mean()) + y0),
        area_px=area,
        outline=outline,
        is_clump=bool(force_clump or size > cfg["clump_area_ratio"] or ragged),
    )


def isolate_fish(fg_mask: np.ndarray, heatmap: np.ndarray, cfg: dict | None = None) -> list[Detection]:
    """Return one Detection per fish or clump, ordered top to bottom by blob."""
    cfg = {**DEFAULTS, **(cfg or {})}
    if fg_mask.shape != heatmap.shape:
        raise ValueError(f"mask {fg_mask.shape} and heat map {heatmap.shape} differ in size")
    # The heat map also covers small holes that make_heatmap filled.
    mask = ((fg_mask > 0) | (heatmap > 0)).astype(np.uint8)
    min_area = cfg["min_area_ratio"] * cfg["fish_area_px"]
    whole_clump = cfg["max_fish_per_blob"] * cfg["fish_area_px"]

    detections = []
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    for blob in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[blob])
        if area < min_area:
            continue
        crop = (slice(y, y + h), slice(x, x + w))
        inside = labels[crop] == blob
        if area > whole_clump:
            detections.append(_describe(inside, x, y, cfg, force_clump=True))
            continue
        parts = _split_blob(heatmap[crop], inside, cfg)
        for i in range(int(parts.max()) + 1):
            detections.append(_describe(parts == i, x, y, cfg, force_clump=False))
    return detections
