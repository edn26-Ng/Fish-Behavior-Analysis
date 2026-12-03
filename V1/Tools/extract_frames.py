"""
Extract spaced, non-duplicate frames from a recording for detector labeling (YOLO boxes).

Stereo recordings (record_usb.py) are side-by-side (left | right): by default the LEFT eye is
saved, so labels line up with the eye used for detection. Use --eye full for normal videos.

Usage (laptop or Pi):
    python V1/Tools/extract_frames.py --video recordings/..._fish_stereo_seg000.mkv \
        --out datasets/frames/session1 --interval 3
    python V1/Tools/extract_frames.py --video recordings/*.mkv --out datasets/frames/all   # several files

~20 min at --interval 3 → ~400 candidate frames; near-duplicates (fish not moving) are skipped.
Preprocessing (de-glare + tank mask from --config) matches track_video.py, so training frames match inference.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root → `import V1...`
from V1.Data_Pipeline.preprocess import preprocess  # noqa: E402
from V1.Data_Pipeline.deglare import deglare  # noqa: E402
from V1.Data_Pipeline.source import _read_ts_file, pick_eye  # noqa: E402


def signature(img: np.ndarray) -> np.ndarray:
    """Tiny grayscale thumbnail for near-duplicate checks."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)


def extract(video: str, out_dir: Path, interval_s: float, eye: str, min_diff: float, cfg: dict,
            skip_start_s: float = 1.0) -> int:
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {video}")
    vp = Path(video)
    ts = _read_ts_file(vp.with_name(vp.stem + "_ts.txt"))  # record_usb.py sidecar = real fps
    if ts and len(ts) > 1 and ts[-1] > ts[0]:
        fps = (len(ts) - 1) / ((ts[-1] - ts[0]) / 1000)
    else:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps > 240:  # mkv timebase sometimes reported as fps
            fps = 30.0
    step = max(1, round(interval_s * fps))
    stem = Path(video).stem
    pre = cfg.get("preprocess", {}) or {}
    dg = pre.get("deglare") or {}
    half = max(1, int(dg.get("window", 5))) // 2 if dg.get("enabled") else 0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    saved = skipped = 0
    last = None

    def save(target: int, window: list[np.ndarray], centre: int) -> None:
        nonlocal saved, last
        raw = deglare(window, centre, int(dg.get("v_min", 190)), int(dg.get("s_max", 70))) if half else window[centre]
        img, _ = preprocess(raw, pre)
        sig = signature(img)
        if last is None or float(np.abs(sig - last).mean()) >= min_diff:
            cv2.imwrite(str(out_dir / f"{stem}_f{target:06d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            last = sig
            saved += 1

    if total > 0:
        # Seek straight to each target (fast for MJPG: every frame is a keyframe). Resumable:
        # frames already in out_dir are skipped, so an interrupted run can simply be rerun.
        skip = round(skip_start_s * fps)  # camera auto-exposure re-settles at each segment start
        for target in range(0, total, step):  # same frame grid as before, so names stay stable
            if target < skip:
                continue
            done = out_dir / f"{stem}_f{target:06d}.jpg"
            if done.exists():
                last = signature(cv2.imread(str(done)))
                skipped += 1
                continue
            first = max(0, target - half)
            cap.set(cv2.CAP_PROP_POS_FRAMES, first)
            window = []
            for _ in range(target + half - first + 1):
                ok, frame = cap.read()
                if not ok:
                    break
                window.append(pick_eye(frame, eye))
            if len(window) > target - first:
                save(target, window, target - first)
        idx = total
    else:
        # No frame count (some raw streams): read sequentially.
        idx = 0
        win: list[tuple[int, np.ndarray]] = []
        while cap.grab():
            if (idx + half) % step <= 2 * half:  # within ±half frames of a target
                ok, frame = cap.retrieve()
                if not ok:
                    break
                if win and win[-1][0] != idx - 1:
                    win = []
                win.append((idx, pick_eye(frame, eye)))
                target = idx - half
                if target >= round(skip_start_s * fps) and target % step == 0:
                    centre = next((k for k, (i, _) in enumerate(win) if i == target), None)
                    if centre is not None:
                        save(target, [w for _, w in win], centre)
                    win = []
            idx += 1
    cap.release()
    print(f"{Path(video).name}: {idx} frames → {saved} saved" + (f", {skipped} already there" if skipped else ""))
    return saved


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract labeling frames from recordings")
    ap.add_argument("--video", required=True, nargs="+", help="one or more video files")
    ap.add_argument("--out", required=True, help="output folder for .jpg frames")
    ap.add_argument("--interval", type=float, default=3.0, help="seconds between candidates (default 3)")
    ap.add_argument("--eye", choices=["left", "right", "full"], default="left",
                    help="stereo half to save (default left); 'full' for non-stereo video")
    ap.add_argument("--min-diff", type=float, default=2.0,
                    help="skip frames whose thumbnail differs less than this (0-255 scale, default 2)")
    ap.add_argument("--skip-start", type=float, default=1.0,
                    help="skip the first N s of each video: auto-exposure re-settles at every segment start (default 1)")
    ap.add_argument("--config", help="pipeline config (e.g. V1/configs/pipeline.yaml): applies its preprocess: section (tank mask)")
    args = ap.parse_args()

    cfg = {}
    if args.config:
        import yaml
        cfg = yaml.safe_load(Path(args.config).read_text())

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    total = sum(extract(v, out, args.interval, args.eye, args.min_diff, cfg, args.skip_start) for v in args.video)
    print(f"Total: {total} frames in {out.resolve()}")


if __name__ == "__main__":
    main()
