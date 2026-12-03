"""
CVAT export(s) → YOLO training set (images/{train,val}, labels/{train,val}, data.yaml).

Export from CVAT: task → Actions → Export task dataset → format **"YOLO 1.1"** (or
"Ultralytics YOLO Detection"), tick **Save images**. Several exports (one per labeling batch)
can be passed at once.

    python V1/Tools/cvat_to_yolo.py --export cvat_batch1.zip cvat_batch2.zip --out datasets/fish_v1
    python V1/Tools/cvat_to_yolo.py --export cvat.zip --images datasets/frames/session1 --out ...  # export without images

Rules baked in (docs/labeling-rules.md):
  - Label `fish` → class 0. Optional label `ignore` (a box around an unreadable clump or glare
    patch) → that area is painted grey in the training image, so the model is never punished
    for "missing" fish nobody could box.
  - Frames with no boxes at all are dropped: in CVAT those are frames nobody labeled yet
    (every real tank frame has fish), not "no fish here".
  - Train/val split ~80/20 in blocks of consecutive frames (val = every 5th block of 5 once there are
    ≥ 50 frames), so near-identical neighbouring frames don't leak between train and val.
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
import zipfile
from pathlib import Path

import cv2
import yaml

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
SKIP_TXT = {"obj.names", "obj.data", "train.txt", "valid.txt", "val.txt", "test.txt", "classes.txt"}
GREY = (114, 114, 114)  # YOLO's own padding colour


def unpack(src: Path, tmp: Path) -> Path:
    if src.is_dir():
        return src
    dest = tmp / src.stem
    with zipfile.ZipFile(src) as z:
        z.extractall(dest)
    return dest


def class_names(root: Path) -> list[str]:
    for f in root.rglob("obj.names"):
        return [l.strip() for l in f.read_text().splitlines() if l.strip()]
    for f in root.rglob("*.yaml"):
        names = (yaml.safe_load(f.read_text()) or {}).get("names")
        if isinstance(names, dict):
            return [names[k] for k in sorted(names)]
        if isinstance(names, list):
            return names
    return ["fish"]


def main() -> None:
    ap = argparse.ArgumentParser(description="CVAT YOLO export(s) → YOLO training dataset")
    ap.add_argument("--export", required=True, nargs="+", help="CVAT export .zip file(s) or unzipped folder(s)")
    ap.add_argument("--images", help="frames folder, only needed if the export has no images")
    ap.add_argument("--out", required=True, help="output dataset folder (gets data.yaml)")
    args = ap.parse_args()

    out = Path(args.out)
    shutil.rmtree(out, ignore_errors=True)
    for s in ("train", "val"):
        (out / "images" / s).mkdir(parents=True)
        (out / "labels" / s).mkdir(parents=True)

    frames_dir = {p.stem: p for p in Path(args.images).rglob("*") if p.suffix.lower() in IMG_EXT} if args.images else {}
    items: dict[str, tuple[Path, list[tuple[int, list[float]]]]] = {}  # stem → (image, [(kind, box)])
    empty = missing = 0
    with tempfile.TemporaryDirectory() as td:
        for e in args.export:
            root = unpack(Path(e), Path(td))
            names = class_names(root)
            kind = {i: ("ignore" if any(w in n.lower() for w in ("ignore", "clump", "glare")) else "fish")
                    for i, n in enumerate(names)}
            imgs = {p.stem: p for p in root.rglob("*") if p.suffix.lower() in IMG_EXT}
            for txt in root.rglob("*.txt"):
                if txt.name in SKIP_TXT:
                    continue
                boxes = []
                for line in txt.read_text().splitlines():
                    parts = line.split()
                    if len(parts) == 5:
                        boxes.append((kind.get(int(parts[0]), "fish"), [float(v) for v in parts[1:]]))
                if not any(k == "fish" for k, _ in boxes):
                    empty += 1
                    continue
                img = imgs.get(txt.stem) or frames_dir.get(txt.stem)
                if img is None:
                    missing += 1
                    continue
                tmp_copy = Path(td) / "imgs" / img.name
                tmp_copy.parent.mkdir(exist_ok=True)
                shutil.copy2(img, tmp_copy)  # keep after this export's temp folder is reused
                items[txt.stem] = (tmp_copy, boxes)

        stems = sorted(items)
        n_fish = n_ign = 0
        block = 5 if len(stems) >= 50 else 1  # small first batches: still get a ~20% val set
        for i, stem in enumerate(stems):
            split = "val" if (i // block) % 5 == 4 else "train"
            img_path, boxes = items[stem]
            im = cv2.imread(str(img_path))
            h, w = im.shape[:2]
            lines = []
            for k, (cx, cy, bw, bh) in boxes:
                if k == "ignore":
                    x0, y0 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
                    x1, y1 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
                    cv2.rectangle(im, (x0, y0), (x1, y1), GREY, -1)
                    n_ign += 1
                else:
                    lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                    n_fish += 1
            cv2.imwrite(str(out / "images" / split / f"{stem}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
            (out / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + "\n")

    n_val = len(list((out / "images" / "val").iterdir()))
    val_dir = "images/val"
    if n_val == 0:  # fewer than 5 labeled frames: validate on train so training can still run
        val_dir = "images/train"
        print("⚠️ Under 5 labeled frames: no val split, validating on train (metrics will look too good).")
    data = {"path": str(out.resolve()), "train": "images/train", "val": val_dir, "nc": 1, "names": ["fish"]}
    (out / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    print(f"{len(stems)} labeled frames ({len(stems) - n_val} train / {n_val} val), "
          f"{n_fish} fish boxes ({n_fish / max(len(stems), 1):.1f}/frame), {n_ign} ignore areas painted grey")
    print(f"Skipped: {empty} frames with no fish boxes (not labeled yet), {missing} labels without an image")
    if missing:
        print("  → export with 'Save images' ticked, or pass --images <frames folder>")
    print(f"Dataset: {out.resolve()}/data.yaml")


if __name__ == "__main__":
    main()
