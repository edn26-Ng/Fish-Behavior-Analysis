"""
Measure how well fish are found, using frames labelled by hand, and fit the fish score weights.

Run from the repo root:
    python V2/tools/fish_labels.py --labels <labels.json> --video <file> --background <empty_tank.png>
    ... --fit     # also fit new weights on the "tuning" frames and measure those instead

A label is a line along a fish's body, in left-eye pixels. Kinds: fish = clearly a fish, unsure = could
be a fish or a shadow (not scored), shadow, other = not a fish. Labels file:
    {"frames": [{"frame": 77, "set": "tuning", "fish": [[[x, y], [x, y]], ...], "unsure": [...], ...}]}
Frames in the "held-out" set are never used for fitting. Settings come from V2/configs/pipeline.yaml.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, for `import V2...`
from V2.pipeline import background, clean  # noqa: E402
from V2.tools.build_background import DEFAULT_CONFIG, load_config  # noqa: E402

FOUND_SHARE = 0.4   # a fish is found when the mask covers this much of its line
FALSE_SHARE = 0.3   # a blob is false when less than this much of it lies near a fish or unsure line
NEAR_PX = 38        # width of "near a line", a bit wider than a fish
SHADOW_WEIGHT = 0.25  # how much shadows count in the fit compared with the whole floor


def read_window(cap: cv2.VideoCapture, frame: int, size: int) -> list[np.ndarray]:
    """`size` left-eye frames centred on `frame`."""
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame - size // 2)
    window = []
    for _ in range(size):
        ok, image = cap.read()
        if not ok:
            raise SystemExit(f"Cannot read the frames around {frame}")
        window.append(clean.left_eye(image))
    return window


def draw(label: dict, kinds: tuple[str, ...], width: int, shape: tuple[int, int]) -> np.ndarray:
    """Bool mask of the lines of these kinds, drawn `width` pixels wide."""
    mask = np.zeros(shape, np.uint8)
    for kind in kinds:
        for line in label.get(kind, []):
            cv2.polylines(mask, [np.round(line).astype(np.int32)], False, 1, width)
    return mask > 0


def covered(line: list, mask: np.ndarray) -> float:
    """Share of a label line that lies on the mask."""
    thin = np.zeros(mask.shape, np.uint8)
    cv2.polylines(thin, [np.round(line).astype(np.int32)], False, 1, 1)
    return float((mask[thin > 0] > 0).mean())


def measure(label: dict, mask: np.ndarray) -> np.ndarray:
    """[fish found, fish, false blobs, blobs, shadows marked, shadows]"""
    fish = [covered(line, mask) >= FOUND_SHARE for line in label.get("fish", [])]
    shadows = [covered(line, mask) >= FOUND_SHARE for line in label.get("shadow", [])]
    count, blobs = cv2.connectedComponents(mask)
    near = draw(label, ("fish", "unsure"), NEAR_PX, mask.shape)
    share = np.bincount(blobs[near], minlength=count) / np.maximum(np.bincount(blobs.ravel()), 1)
    return np.array([sum(fish), len(fish), int((share[1:] < FALSE_SHARE).sum()), count - 1,
                     sum(shadows), len(shadows)])


def fit_weights(samples: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> list[float]:
    """Logistic regression (Newton's method) on (terms, is_fish, importance) from each frame."""
    terms, is_fish, importance = (np.concatenate(part).astype(np.float64) for part in zip(*samples))
    weights = np.zeros(terms.shape[1])
    for _ in range(30):
        score = 1 / (1 + np.exp(-terms @ weights))
        slope = terms.T @ (importance * (is_fish - score)) - 1e-6 * weights
        curve = (terms * (importance * score * (1 - score))[:, None]).T @ terms + 1e-6 * np.eye(len(weights))
        step = np.linalg.solve(curve, slope)
        weights += step
        if np.abs(step).max() < 1e-6:
            break
    return [round(float(w), 3) for w in weights]


def training_pixels(label: dict, cleaned: np.ndarray, empty: np.ndarray, tank_mask: np.ndarray,
                    cfg: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fish pixels, and floor and shadow pixels away from any fish. Each group counts by its weight."""
    floor, difference = background.compare(cleaned, empty, tank_mask, cfg["floor_yellowness"])
    shape = tank_mask.shape
    fish = draw(label, ("fish",), 11, shape)[floor]
    clear = ~draw(label, ("fish", "unsure"), 44, shape)[floor]
    shadow = draw(label, ("shadow",), 11, shape)[floor] & ~draw(label, ("fish",), 30, shape)[floor]
    parts = [(fish, 1, 1.0), (clear, 0, 1.0), (shadow, 0, SHADOW_WEIGHT)]
    picked = [(np.flatnonzero(where)[::3], value, weight) for where, value, weight in parts if where.any()]
    return (background.score_terms(difference[np.concatenate([p[0] for p in picked])]),
            np.concatenate([np.full(len(i), value) for i, value, _ in picked]),
            np.concatenate([np.full(len(i), weight / len(i)) for i, _, weight in picked]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure fish detection on hand-labelled frames.")
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--background", required=True, type=Path, help="empty-tank picture")
    parser.add_argument("--config", default=DEFAULT_CONFIG, type=Path)
    parser.add_argument("--fit", action="store_true", help="fit new weights on the tuning frames")
    args = parser.parse_args()

    cfg = load_config(args.config)
    clean_cfg, bg_cfg = cfg.get("clean") or {}, background.settings(cfg.get("background"))
    empty = cv2.imread(str(args.background))
    cap = cv2.VideoCapture(str(args.video))
    if empty is None or not cap.isOpened():
        raise SystemExit("Cannot open the video or the empty-tank picture")
    size = int(clean.settings(clean_cfg)["deglare"]["window"])

    frames = []
    for label in json.loads(args.labels.read_text(encoding="utf-8"))["frames"]:
        window = read_window(cap, label["frame"], size)
        frames.append((label, *clean.clean_frame(window[size // 2], clean_cfg, window)))
    cap.release()

    if args.fit:
        bg_cfg["weights"] = fit_weights([training_pixels(label, cleaned, empty, tank_mask, bg_cfg)
                                         for label, cleaned, tank_mask in frames if label["set"] == "tuning"])
        print("weights:", bg_cfg["weights"])
    for name in ("tuning", "held-out"):
        rows = [measure(label, background.subtract_background(cleaned, empty, tank_mask, bg_cfg))
                for label, cleaned, tank_mask in frames if label["set"] == name]
        if rows:
            found, fish, false, blobs, marked, shadows = np.sum(rows, axis=0)
            print(f"{name} ({len(rows)} frames): {found} of {fish} clear fish found, "
                  f"{false} of {blobs} blobs false, {marked} of {shadows} shadows marked")


if __name__ == "__main__":
    main()
