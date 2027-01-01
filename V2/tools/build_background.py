"""
Make the empty-tank picture that fish are compared with: the median of frames spread over a recording.

Run from the repo root, once per camera position. Longer recordings give a cleaner picture.
    python V2/tools/build_background.py --video recordings/<name>.mkv
    python V2/tools/build_background.py --video <file> --out runs/background/tank1.png --frames 100

Expects side-by-side stereo video and uses the left eye. Settings come from the `clean` and
`background` sections of V2/configs/filter_settings, or the defaults in V2/pipeline if it is missing.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, for `import V2...`
from V2.pipeline import apply_filters, background_subtraction  # noqa: E402

DEFAULT_CONFIG = Path("V2/configs/filter_settings")
DEFAULT_OUT = "runs/background/empty_tank.png"


def load_config(path: Path) -> dict:
    if not path.exists():
        if path != DEFAULT_CONFIG:
            raise SystemExit(f"Cannot find config {path}")
        print(f"{path} not found, using the default settings")
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def cleaned_frames(video: Path, count: int, clean_cfg: dict):
    """Yield `count` cleaned frames, evenly spaced. Neighbours are read for glare removal."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {video}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    half = max(1, int(apply_filters.settings(clean_cfg)["deglare"]["window"])) // 2
    if total < 2 * half + 1:
        raise SystemExit(f"{video} is too short ({total} frames)")
    # dict.fromkeys drops repeats when the video has fewer frames than asked for.
    centres = dict.fromkeys(np.linspace(half, total - 1 - half, count).round().astype(int).tolist())
    for centre in centres:
        cap.set(cv2.CAP_PROP_POS_FRAMES, centre - half)
        window = []
        for _ in range(2 * half + 1):
            ok, frame = cap.read()
            if not ok:
                break
            window.append(apply_filters.left_eye(frame))
        if len(window) == 2 * half + 1:
            yield apply_filters.clean_frame(window[half], clean_cfg, window)[0]
        else:
            print(f"Skipped frame {centre}: could not read it and its neighbours")
    cap.release()


def main() -> None:
    parser = argparse.ArgumentParser(description="Make the empty-tank picture from a recording.")
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--config", default=DEFAULT_CONFIG, type=Path)
    parser.add_argument("--out", type=Path, help="PNG to write (default: background.path in the config)")
    parser.add_argument("--frames", default=100, type=int, help="frames to use (default: 100)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    background_cfg = cfg.get("background") or {}
    out = args.out or Path(background_cfg.get("path") or DEFAULT_OUT)

    frames = list(cleaned_frames(args.video, args.frames, cfg.get("clean") or {}))
    if not frames:
        raise SystemExit("No frames could be read")
    picture = background_subtraction.build_background(frames, background_cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out), picture):
        raise SystemExit(f"Could not write {out}")
    print(f"Saved {out} from {len(frames)} frames")


if __name__ == "__main__":
    main()
