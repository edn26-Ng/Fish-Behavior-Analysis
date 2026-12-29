"""
Find each fish in a recording and save the results.

Runs every V2 step on each left-eye frame: clean, subtract the empty tank, make the heat map,
split touching fish. Saves two files in output.dir (settings: V2/configs/pipeline.yaml):
  <video>_fish.csv      one row per fish or clump per frame, in left-eye pixels.
                        A frame where nothing was found has one row with an empty `det`.
  <video>_overlay.mp4   the video with the results drawn on it.
                        Green outline = one fish. Red box = clump too dense to split.

With --views it also saves two full-size videos for checking the steps by eye:
  <video>_blackout.mp4  the original colours where step 2 found fish, black everywhere else.
  <video>_heatmap.mp4   the heat map from step 3 drawn over the original video. Red = middle of a
                        fish, blue = its edge. Each shape has its own red peak.

Run from the repo root, after V2/tools/build_background.py has made the empty-tank picture:
    python V2/tools/isolate_fish.py --video <recording.mkv>
    ... --max-seconds 60      # quick test on the first minute
    ... --no-overlay          # skip the overlay video
    ... --views               # also save the blackout and heat map videos
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import deque
from pathlib import Path
from typing import Iterable, Iterator

import cv2
import numpy as np
import yaml

# Allow running from the repo root without installing anything.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from V2.pipeline import background, clean, heatmap, isolate

COLUMNS = ["video", "frame", "timestamp_s", "det", "x1", "y1", "x2", "y2", "cx", "cy",
           "area_px", "is_clump"]
FISH_COLOR, CLUMP_COLOR = (80, 255, 80), (60, 60, 255)  # BGR


def read_timestamps(video: Path) -> list[float] | None:
    """Camera times in ms from <video>_ts.txt (one per frame, '#' header), or None."""
    path = video.with_name(video.stem + "_ts.txt")
    if not path.exists():
        return None
    lines = path.read_text().splitlines()
    return [float(line) for line in lines if line.strip() and not line.startswith("#")] or None


def measure_fps(cap: cv2.VideoCapture, times: list[float] | None) -> float:
    if times and len(times) > 1 and times[-1] > times[0]:
        return (len(times) - 1) / ((times[-1] - times[0]) / 1000)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not 0 < fps <= 240:
        raise SystemExit("The video has no usable frame rate and no _ts.txt file next to it.")
    return fps


def read_frames(cap: cv2.VideoCapture) -> Iterator[np.ndarray]:
    """Left-eye frames one by one."""
    while True:
        ok, frame = cap.read()
        if not ok:
            return
        yield clean.left_eye(frame)


def with_neighbours(frames: Iterable[np.ndarray], size: int) -> Iterator[tuple[np.ndarray, list]]:
    """Each frame with the frames around it (`size` in total, fewer at the ends of the video)."""
    half = max(1, size) // 2
    buf: deque[np.ndarray] = deque()
    at = 0  # position in buf of the next frame to hand out
    for frame in frames:
        buf.append(frame)
        if len(buf) - at > half:
            yield buf[at], list(buf)
            at += 1
            if at > half:
                buf.popleft()
                at -= 1
    while at < len(buf):
        yield buf[at], list(buf)
        at += 1
        if at > half:
            buf.popleft()
            at -= 1


def draw_heat(image: np.ndarray, heat: np.ndarray, strength: float) -> np.ndarray:
    """The image with the heat map in colour on top. Pixels with no heat stay as they are."""
    tint = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    mixed = cv2.addWeighted(image, 1 - strength, tint, strength, 0)
    return np.where((heat > 0.05)[..., None], mixed, image)


def save_frame(writers: dict[Path, cv2.VideoWriter], path: Path, picture: np.ndarray, fps: float) -> None:
    """Add a picture to the video at `path`. The first picture opens the video and sets its size."""
    if path not in writers:
        codec = cv2.VideoWriter_fourcc(*"mp4v")
        writers[path] = cv2.VideoWriter(str(path), codec, fps, picture.shape[1::-1])
        if not writers[path].isOpened():
            raise SystemExit(f"Cannot write the video: {path}")
    writers[path].write(picture)


def draw_overlay(image: np.ndarray, heat: np.ndarray, detections: list, label: str,
                 cfg: dict) -> np.ndarray:
    scale = float(cfg.get("overlay_scale", 0.5))
    # Video encoders need even sizes.
    size = tuple(int(n * scale) // 2 * 2 for n in (image.shape[1], image.shape[0]))
    out = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    if cfg.get("show_heatmap", True):
        out = draw_heat(out, cv2.resize(heat, size, interpolation=cv2.INTER_AREA), 0.4)
    for n, det in enumerate(detections, start=1):
        color = CLUMP_COLOR if det.is_clump else FISH_COLOR
        cv2.polylines(out, [np.int32(np.asarray(det.outline) * scale)], True, color, 1, cv2.LINE_AA)
        x1, y1, x2, y2 = (int(v * scale) for v in det.bbox)
        if det.is_clump:
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.putText(out, str(n), (x1, y1 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
    cv2.rectangle(out, (0, 0), (430, 24), (0, 0, 0), -1)
    cv2.putText(out, label, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def load_background(path: Path, shape: tuple[int, int]) -> np.ndarray:
    picture = cv2.imread(str(path))
    if picture is None:
        raise SystemExit(f"No empty-tank picture at {path}. Run V2/tools/build_background.py first.")
    if picture.shape[:2] != shape:
        raise SystemExit(f"The empty-tank picture is {picture.shape[1]}x{picture.shape[0]} but the "
                         f"video frame is {shape[1]}x{shape[0]}. Build it again from this camera.")
    return picture


def run(video: Path, cfg: dict, max_seconds: float | None = None, views: bool = False) -> None:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {video}")
    times = read_timestamps(video)
    fps = measure_fps(cap, times)

    out_cfg = cfg["output"]
    out_dir = Path(out_cfg["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{video.stem}_fish.csv"
    overlay_path = out_dir / f"{video.stem}_overlay.mp4" if out_cfg.get("overlay", True) else None

    window = int(cfg["clean"]["deglare"]["window"]) if cfg["clean"]["deglare"]["enabled"] else 1
    frames = with_neighbours(read_frames(cap), window)
    empty_tank = None
    writers: dict[Path, cv2.VideoWriter] = {}
    count = fish_total = clump_total = 0
    start = time.perf_counter()

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        rows = csv.writer(f)
        rows.writerow(COLUMNS)
        for index, (raw, neighbours) in enumerate(frames):
            seconds = (times[index] - times[0]) / 1000 if times and index < len(times) else index / fps
            if max_seconds is not None and seconds > max_seconds:
                break

            cleaned, tank_mask = clean.clean_frame(raw, cfg["clean"], window=neighbours)
            if empty_tank is None:
                empty_tank = load_background(Path(cfg["background"]["path"]), cleaned.shape[:2])
            fg = background.subtract_background(cleaned, empty_tank, tank_mask, cfg["background"])
            heat = heatmap.make_heatmap(fg, cfg["heatmap"])
            detections = isolate.isolate_fish(fg, heat, cfg["isolate"])

            clumps = sum(d.is_clump for d in detections)
            fish = len(detections) - clumps
            head = [video.name, index, round(seconds, 6)]
            for n, d in enumerate(detections, start=1):
                rows.writerow(head + [n, *(round(float(v), 2) for v in (*d.bbox, *d.center)),
                                      int(d.area_px), int(d.is_clump)])
            if not detections:
                rows.writerow(head + [""] * (len(COLUMNS) - len(head)))

            if overlay_path:
                label = f"frame {index}  {seconds:.2f}s  fish {fish}  clumps {clumps}"
                picture = draw_overlay(raw, heat, detections, label, out_cfg)
                save_frame(writers, overlay_path, picture, fps)
            if views:
                fish_only = cv2.bitwise_and(raw, raw, mask=fg)
                save_frame(writers, out_dir / f"{video.stem}_blackout.mp4", fish_only, fps)
                save_frame(writers, out_dir / f"{video.stem}_heatmap.mp4", draw_heat(raw, heat, 0.65), fps)

            count += 1
            fish_total += fish
            clump_total += clumps
            if count % 100 == 0:
                print(f"  frame {count}  {count / (time.perf_counter() - start):.1f} fps")

    cap.release()
    for writer in writers.values():
        writer.release()
    if not count:
        raise SystemExit(f"No frames could be read from {video}")
    print(f"{count} frames in {time.perf_counter() - start:.1f}s. Per frame on average: "
          f"{fish_total / count:.1f} single fish, {clump_total / count:.1f} clumps.")
    for path in (csv_path, *writers):
        print(f"Saved {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Find each fish in a recording (V2)")
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--config", default="V2/configs/pipeline.yaml", type=Path)
    parser.add_argument("--background", default=None, help="Use this empty-tank picture instead")
    parser.add_argument("--max-seconds", type=float, default=None, help="Stop after this much video")
    parser.add_argument("--no-overlay", action="store_true", help="Skip the overlay video")
    parser.add_argument("--views", action="store_true", help="Also save the blackout and heat map videos")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.background:
        cfg["background"]["path"] = args.background
    if args.no_overlay:
        cfg["output"]["overlay"] = False
    run(args.video, cfg, args.max_seconds, args.views)


if __name__ == "__main__":
    main()
