"""
Model-assisted labeling: the current fish detector boxes unlabeled frames, so in CVAT you only
fix its mistakes (delete wrong boxes, add missed fish) instead of boxing from scratch.

Usage (Colab or laptop, repo root):
    python V1/Tools/prelabel.py --model models/tilapia_v1.pt \
        --images datasets/frames/session1 --out prelabel_cvat.zip

Output (default --format cvat): a zip in CVAT's "YOLO 1.1" layout (obj.names, obj.data,
train.txt, obj_train_data/<frame>.txt). In CVAT: create the task from the SAME frame images,
then Actions → Upload annotations → YOLO 1.1 → this zip. Boxes appear under label `fish`.
--format yolo writes a plain folder (images + .txt + data.yaml) instead.

--conf is lowish on purpose: deleting a wrong box is faster than drawing a missed one.
"""

from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path

from ultralytics import YOLO

IMG_EXT = {".jpg", ".jpeg", ".png"}


def main() -> None:
    ap = argparse.ArgumentParser(description="Pre-label frames with the fish detector")
    ap.add_argument("--model", required=True, help="trained weights, e.g. models/tilapia_v1.pt")
    ap.add_argument("--images", required=True, help="folder of frames (extract_frames.py output)")
    ap.add_argument("--out", required=True, help="cvat: output .zip · yolo: output folder")
    ap.add_argument("--format", choices=["cvat", "yolo"], default="cvat")
    ap.add_argument("--conf", type=float, default=0.3, help="min confidence to keep a box (default 0.3)")
    ap.add_argument("--imgsz", type=int, default=1280, help="must match training size (default 1280)")
    args = ap.parse_args()

    model = YOLO(args.model)
    images = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in IMG_EXT)
    if not images:
        raise SystemExit(f"No images in {args.images}")

    labels: dict[Path, str] = {}
    total = 0
    for i, img in enumerate(images, 1):
        res = model.predict(str(img), conf=args.conf, imgsz=args.imgsz, verbose=False)[0]
        lines = [f"0 {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for x, y, w, h in res.boxes.xywhn.tolist()]
        labels[img] = "\n".join(lines) + ("\n" if lines else "")
        total += len(lines)
        if i % 25 == 0:
            print(f"  {i}/{len(images)} frames", flush=True)

    out = Path(args.out)
    if args.format == "cvat":
        out.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("obj.names", "fish\n")
            z.writestr("obj.data", "classes = 1\nnames = obj.names\ntrain = train.txt\n")
            z.writestr("train.txt", "".join(f"obj_train_data/{img.name}\n" for img in images))
            for img, txt in labels.items():
                z.writestr(f"obj_train_data/{img.stem}.txt", txt)
        print(f"{len(images)} frames, {total} boxes ({total / len(images):.1f}/frame) → {out.resolve()}")
        print("CVAT: task with these frames → Actions → Upload annotations → YOLO 1.1 → this zip")
    else:
        out.mkdir(parents=True, exist_ok=True)
        for img, txt in labels.items():
            shutil.copy2(img, out / img.name)
            (out / f"{img.stem}.txt").write_text(txt)
        (out / "data.yaml").write_text("nc: 1\nnames: ['fish']\n")
        print(f"{len(images)} frames, {total} boxes → {out.resolve()}")


if __name__ == "__main__":
    main()
