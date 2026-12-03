"""
Model-assisted labeling: run the current fish detector on unlabeled frames and write YOLO
labels, so in Roboflow you only fix mistakes instead of boxing every fish from scratch.

Usage (laptop or Colab, repo root):
    python V1/Tools/prelabel.py --model models/tilapia_v1.pt \
        --images datasets/frames/session1 --out datasets/prelabel/session1

Output folder = images + one .txt per image (`0 cx cy w h`, normalized) + data.yaml.
Upload the whole folder to the same Roboflow project: boxes appear as annotations to correct.
--conf is deliberately lowish: deleting a wrong box is faster than drawing a missed one.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

IMG_EXT = {".jpg", ".jpeg", ".png"}


def main() -> None:
    ap = argparse.ArgumentParser(description="Pre-label frames with the fish detector (YOLO format)")
    ap.add_argument("--model", required=True, help="trained weights, e.g. models/tilapia_v1.pt")
    ap.add_argument("--images", required=True, help="folder of frames (extract_frames.py output)")
    ap.add_argument("--out", required=True, help="output folder (images + .txt labels + data.yaml)")
    ap.add_argument("--conf", type=float, default=0.3, help="min confidence to keep a box (default 0.3)")
    ap.add_argument("--imgsz", type=int, default=1280, help="must match training size (default 1280)")
    args = ap.parse_args()

    model = YOLO(args.model)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    images = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in IMG_EXT)
    if not images:
        raise SystemExit(f"No images in {args.images}")

    total = 0
    for i, img in enumerate(images, 1):
        res = model.predict(str(img), conf=args.conf, imgsz=args.imgsz, verbose=False)[0]
        lines = [f"0 {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for x, y, w, h in res.boxes.xywhn.tolist()]
        shutil.copy2(img, out / img.name)
        (out / f"{img.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        total += len(lines)
        if i % 25 == 0:
            print(f"  {i}/{len(images)} frames", flush=True)

    (out / "data.yaml").write_text("nc: 1\nnames: ['fish']\n")
    print(f"{len(images)} frames, {total} boxes ({total / len(images):.1f} per frame) → {out.resolve()}")
    print("Upload this folder to the Roboflow project, fix boxes, export YOLOv8 again, retrain.")


if __name__ == "__main__":
    main()
