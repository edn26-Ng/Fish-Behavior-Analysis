"""
Quick visual check of a trained detector on a video: left eye only, boxes + track IDs,
saved as an .mp4 you can watch. Runs on a laptop CPU (slow, so keep clips short).

Usage:
    python V1/Tools/preview_model.py --model models/tilapia_v1.pt \
        --video C:/Users/Evand/fish_videos/20261123_155904_tank1_stereo_seg002.mkv --start 60 --seconds 20
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
from ultralytics import YOLO


def main() -> None:
    ap = argparse.ArgumentParser(description="Draw model boxes/IDs on a short video clip")
    ap.add_argument("--model", required=True, help="weights, e.g. models/tilapia_v1.pt")
    ap.add_argument("--video", required=True, help="recording (.mkv/.mp4)")
    ap.add_argument("--start", type=float, default=0.0, help="start time in seconds")
    ap.add_argument("--seconds", type=float, default=20.0, help="clip length in seconds")
    ap.add_argument("--eye", choices=["left", "right", "full"], default="left",
                    help="side-by-side half to use (default left); 'full' for normal video")
    ap.add_argument("--conf", type=float, default=0.25, help="hide boxes below this confidence")
    ap.add_argument("--imgsz", type=int, default=1280, help="same as training")
    ap.add_argument("--no-track", action="store_true", help="boxes only, no track IDs")
    ap.add_argument("--out", help="output .mp4 (default runs/preview/<video>_<start>s.mp4)")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(args.start * fps))
    n = int(args.seconds * fps)

    out = Path(args.out or f"runs/preview/{Path(args.video).stem}_{int(args.start)}s.mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.model)
    writer = None
    t0 = time.time()
    for i in range(n):
        ok, frame = cap.read()
        if not ok:
            break
        if args.eye != "full":
            h = frame.shape[1] // 2
            frame = frame[:, :h] if args.eye == "left" else frame[:, h:2 * h]
        kw = dict(conf=args.conf, imgsz=args.imgsz, max_det=300, verbose=False)
        r = (model.predict(frame, **kw) if args.no_track else
             model.track(frame, persist=True, tracker="bytetrack.yaml", **kw))[0]
        img = r.plot(line_width=2, font_size=12, labels=not args.no_track, conf=False)
        cv2.putText(img, f"t={args.start + i / fps:6.1f}s  fish={len(r.boxes)}", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 255), 3)
        if writer is None:
            writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                     (img.shape[1], img.shape[0]))
        writer.write(img)
        if i % 30 == 0:
            el = time.time() - t0
            print(f"\r{i}/{n} frames  ({(i + 1) / max(el, 1e-6):.1f} fps)", end="", flush=True)
    cap.release()
    if writer:
        writer.release()
    print(f"\nSaved {out.resolve()}")


if __name__ == "__main__":
    main()
