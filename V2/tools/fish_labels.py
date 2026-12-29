"""
Measure how well fish are found, using frames labelled by hand, and train the fish score.

Run from the repo root:
    python V2/tools/fish_labels.py --labels <labels.json> --video <file> --background <empty_tank.png>
    ... --train <fish_model.json>   # first train on the "tuning" frames, save the model there and use it

A label is a line along a fish's body, in left-eye pixels. Kinds: fish = clearly a fish, unsure = could
be a fish or a shadow (not scored), shadow, other = not a fish. Labels file:
    {"frames": [{"frame": 77, "set": "tuning", "fish": [[[x, y], [x, y]], ...], "unsure": [...], ...}]}
Frames in the "held-out" set are never used for training. Settings come from V2/configs/filter_settings.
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
NETWORKS, HIDDEN, EPOCHS, LEARNING_RATE = 3, 24, 12, 0.004
PIXELS_PER_FRAME = 12000
SHADOW_WEIGHT = 0.25  # how much shadows count in training compared with the whole floor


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
    """[fish found, fish, false blobs, blobs, shadows marked, shadows, unsure marked, unsure]"""
    fish = [covered(line, mask) >= FOUND_SHARE for line in label.get("fish", [])]
    shadows = [covered(line, mask) >= FOUND_SHARE for line in label.get("shadow", [])]
    count, blobs = cv2.connectedComponents(mask)
    near = draw(label, ("fish", "unsure"), NEAR_PX, mask.shape)
    share = np.bincount(blobs[near], minlength=count) / np.maximum(np.bincount(blobs.ravel()), 1)
    return np.array([sum(fish), len(fish), int((share[1:] < FALSE_SHARE).sum()), count - 1,
                     sum(shadows), len(shadows),
                     sum(covered(line, mask) >= FOUND_SHARE for line in label.get("unsure", [])),
                     len(label.get("unsure", []))])


def train_one(x: np.ndarray, y: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Train one small network with the Adam method. Returns its hidden and output weights."""
    rng = np.random.default_rng(seed)
    x = np.column_stack([x, np.ones(len(x), np.float32)])
    size = x.shape[1] + HIDDEN
    weights = [(rng.normal(size=(x.shape[1], HIDDEN)) * np.sqrt(2 / size)).astype(np.float32),
               (rng.normal(size=HIDDEN + 1) * np.sqrt(2 / size)).astype(np.float32)]
    mean, square, step = [0, 0], [0, 0], 0
    for _ in range(EPOCHS):
        order = rng.permutation(len(x))
        for start in range(0, len(x), 512):
            rows = order[start:start + 512]
            hidden = np.maximum(x[rows] @ weights[0], 0)
            score = 1 / (1 + np.exp(-(hidden @ weights[1][:-1] + weights[1][-1])))
            error = (score - y[rows]) / len(rows)
            back = (error[:, None] * weights[1][:-1]) * (hidden > 0)
            slopes = [x[rows].T @ back, np.append(hidden.T @ error, error.sum())]
            step += 1
            for i, slope in enumerate(slopes):
                mean[i] = 0.9 * mean[i] + 0.1 * slope
                square[i] = 0.999 * square[i] + 0.001 * slope ** 2
                change = (mean[i] / (1 - 0.9 ** step)) / (np.sqrt(square[i] / (1 - 0.999 ** step)) + 1e-8)
                weights[i] = (weights[i] - LEARNING_RATE * change).astype(np.float32)
    return weights[0], weights[1]


def train(samples: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> dict[str, np.ndarray]:
    """Train NETWORKS networks on (features, is_fish, importance) from each frame, joined into one model."""
    rng = np.random.default_rng(0)
    x, y = [], []
    for features, is_fish, importance in samples:  # the same number of pixels from every frame
        rows = rng.choice(len(is_fish), PIXELS_PER_FRAME, p=importance / importance.sum())
        x.append(features[rows])
        y.append(is_fish[rows])
    x, y = np.concatenate(x), np.concatenate(y).astype(np.float32)
    mean, spread = x.mean(axis=0), x.std(axis=0) + 1e-6
    x = np.clip((x - mean) / spread, -5, 5)
    parts = [train_one(x, y, seed) for seed in range(NETWORKS)]
    # Averaging the networks' outputs is the same as one wider network with its output weights divided.
    output = [part[1][:-1] / NETWORKS for part in parts] + [[sum(part[1][-1] for part in parts) / NETWORKS]]
    return {"mean": mean, "spread": spread, "hidden": np.hstack([part[0] for part in parts]),
            "output": np.concatenate(output).astype(np.float32)}


def save_model(model: dict[str, np.ndarray], path: Path) -> None:
    rounded = {name: [[round(float(v), 4) for v in row] if np.ndim(row) else round(float(row), 6)
                      for row in table] for name, table in model.items()}
    lines = [f'"{name}": {json.dumps(table)}' for name, table in rounded.items()]
    path.write_text("{\n" + ",\n".join(lines) + "\n}\n", encoding="utf-8")


def training_pixels(label: dict, cleaned: np.ndarray, empty: np.ndarray, tank_mask: np.ndarray,
                    cfg: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fish pixels, and floor and shadow pixels away from any fish. Each group counts by its weight."""
    floor, features = background.compare(cleaned, empty, tank_mask, cfg["floor_yellowness"])
    shape = tank_mask.shape
    fish = draw(label, ("fish",), 11, shape)[floor]
    clear = ~draw(label, ("fish", "unsure"), 44, shape)[floor]
    shadow = draw(label, ("shadow",), 11, shape)[floor] & ~draw(label, ("fish",), 30, shape)[floor]
    parts = [(fish, 1, 1.0), (clear, 0, 1.0), (shadow, 0, SHADOW_WEIGHT)]
    picked = [(np.flatnonzero(where)[::3], value, weight) for where, value, weight in parts if where.any()]
    return (features[np.concatenate([p[0] for p in picked])],
            np.concatenate([np.full(len(i), value) for i, value, _ in picked]),
            np.concatenate([np.full(len(i), weight / len(i)) for i, _, weight in picked]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure fish detection on hand-labelled frames.")
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--background", required=True, type=Path, help="empty-tank picture")
    parser.add_argument("--config", default=DEFAULT_CONFIG, type=Path)
    parser.add_argument("--train", type=Path, metavar="MODEL", help="train on the tuning frames, save here")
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

    if args.train:
        save_model(train([training_pixels(label, cleaned, empty, tank_mask, bg_cfg)
                          for label, cleaned, tank_mask in frames if label["set"] == "tuning"]), args.train)
        bg_cfg["model"] = str(args.train)
        print(f"Saved {args.train}")
    for name in ("tuning", "held-out"):
        rows = [measure(label, background.subtract_background(cleaned, empty, tank_mask, bg_cfg))
                for label, cleaned, tank_mask in frames if label["set"] == name]
        if rows:
            found, fish, false, blobs, marked, shadows, unsure_marked, unsure = np.sum(rows, axis=0)
            print(f"{name} ({len(rows)} frames): {found} of {fish} clear fish found, "
                  f"{false} of {blobs} blobs false, {marked} of {shadows} shadows and "
                  f"{unsure_marked} of {unsure} unsure shapes marked")


if __name__ == "__main__":
    main()
