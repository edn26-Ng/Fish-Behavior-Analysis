"""
Tracking-quality report: is the tracker following the fish, or inventing/swapping IDs?

Usage:
    python V1/Tools/track_report.py --csv runs/tracks/seg000.csv [--fish-count 75]

What it reports (from the track_video.py CSV alone):
  - fish detected per frame       → detector recall (compare with a hand count of one frame)
  - unique IDs vs fish in view    → every extra ID is a fish that lost its ID at least once
  - ID breaks per minute          → new IDs that appear after the first second (≈ ID switches/losses)
  - track lengths                 → share of detections that sit in tracks ≥ --min-track-s
  - gaps                          → IDs that vanish and come back (re-found after occlusion: good)
  - impossible jumps              → centre moves > --max-jump-bodies box diagonals in one frame (ID swap)

Pass (rough, tighten later): typical track ≥ 10 s (or the whole clip if shorter),
extra long-lived IDs ≤ 25% of the fish in view per minute, ≥ 80% of detections in tracks ≥ 1 s,
impossible jumps ≈ 0, ID breaks/min small vs fish in view. Always confirm with replay.py.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd


def load_csv(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    need = {"frame", "timestamp_s", "track_id", "x1", "y1", "x2", "y2", "cx", "cy"}
    missing = need - set(df.columns)
    if missing:
        raise SystemExit(f"{csv_path} is missing columns {sorted(missing)} (not a track_video.py CSV?)")
    df = df.dropna(subset=["track_id"]).copy()
    df["track_id"] = df["track_id"].astype(int)
    df["diag"] = np.hypot(df.x2 - df.x1, df.y2 - df.y1)
    return df.sort_values(["track_id", "frame"])


def summarize(df: pd.DataFrame, fish_count: int | None, min_track_s: float, max_jump_bodies: float) -> dict:
    frames = df.frame.max() - df.frame.min() + 1
    span_s = df.timestamp_s.max() - df.timestamp_s.min()
    fps = (frames - 1) / span_s if span_s > 0 else float("nan")
    per_frame = df.groupby("frame").size().reindex(range(df.frame.min(), df.frame.max() + 1), fill_value=0)

    g = df.groupby("track_id")
    first, last = g.timestamp_s.min(), g.timestamp_s.max()
    dur = last - first
    n_rows = g.size()
    span_frames = g.frame.max() - g.frame.min() + 1
    gaps = (span_frames - n_rows) > 0

    t0 = df.timestamp_s.min()
    late_ids = int((first > t0 + 1.0).sum())  # IDs born after the first second
    minutes = max(span_s / 60, 1e-9)

    # Frame-to-frame jumps within an ID, relative to that fish's box size.
    d = df.copy()
    step = d.groupby("track_id").frame.diff()
    move = np.hypot(d.groupby("track_id").cx.diff(), d.groupby("track_id").cy.diff())
    body = d.groupby("track_id").diag.transform("median")
    per_frame_move = move / step
    jumps = d[(step >= 1) & (per_frame_move > max_jump_bodies * body)]

    long_ids = dur[dur >= min_track_s].index
    # Track length seen by a typical detection (weights long tracks by their rows), so a pile of
    # 2-frame junk IDs doesn't hide that the real fish are tracked for the whole clip.
    w_med = float(np.median(np.repeat(dur.values, n_rows.values)))
    return {
        "frames": int(frames), "seconds": span_s, "fps": fps,
        "fish_per_frame": per_frame.describe(percentiles=[0.5]),
        "frames_empty": int((per_frame == 0).sum()),
        "ids": int(df.track_id.nunique()),
        "fish_count": fish_count,
        "id_breaks_per_min": late_ids / minutes,
        "median_track_s": w_med,
        "long_ids": int(len(long_ids)),
        "extra_ids_per_min": max(0.0, len(long_ids) - float(per_frame.median())) / minutes,
        "share_long": float(df.track_id.isin(long_ids).mean()),
        "short_ids": int((dur < min_track_s).sum()),
        "ids_with_gaps": int(gaps.sum()),
        "jumps": jumps[["frame", "timestamp_s", "track_id", "cx", "cy"]],
        "top_tracks": dur.sort_values(ascending=False).head(5),
    }


def print_report(r: dict, min_track_s: float, max_jump_bodies: float) -> None:
    fp = r["fish_per_frame"]
    print(f"Video: {r['frames']} frames, {r['seconds']:.1f} s ({r['fps']:.1f} fps)\n")
    print("DETECTION")
    print(f"  fish per frame   median {fp['50%']:.0f} · mean {fp['mean']:.1f} · min {fp['min']:.0f} · max {fp['max']:.0f}")
    print(f"  frames with none {r['frames_empty']}")
    if r["fish_count"]:
        print(f"  vs ~{r['fish_count']} fish in the tank (not all are in view; hand-count one frame to judge recall)")
    print("\nTRACKING")
    print(f"  unique IDs       {r['ids']}  (median {fp['50%']:.0f} in view → each extra ID = a lost/restarted track)")
    print(f"  ID breaks/min    {r['id_breaks_per_min']:.1f}  (new IDs after the first second)")
    print(f"  IDs ≥{min_track_s:g} s       {r['long_ids']}  (the real fish tracks; compare with fish in view)")
    print(f"  extra IDs/min    {r['extra_ids_per_min']:.1f}  (long IDs beyond fish in view, per minute: restarts/swaps)")
    print(f"  typical track    {r['median_track_s']:.1f} s  (median track length per detection)")
    print(f"  in tracks ≥{min_track_s:g} s  {100 * r['share_long']:.0f}% of detections  ({r['short_ids']} short IDs, drop before features)")
    print(f"  IDs with gaps    {r['ids_with_gaps']}  (lost then re-found: occlusion handled)")
    j = r["jumps"]
    print(f"  impossible jumps {len(j)}  (> {max_jump_bodies:g} body length in one frame → likely ID swap)")
    if len(j):
        print(j.head(10).to_string(index=False, float_format=lambda v: f"{v:.2f}"))
        print("  → check these moments in replay.py")
    print("\nLongest tracks (s):", ", ".join(f"id {i}: {s:.0f}" for i, s in r["top_tracks"].items()))

    ok = (r["median_track_s"] >= min(10, 0.8 * r["seconds"])
          and r["extra_ids_per_min"] <= 0.25 * max(fp["50%"], 1)) and r["share_long"] >= 0.8 and len(j) <= max(1, r["frames"] // 3000)
    print(f"\nVerdict: {'✅ tracking usable for features' if ok else '⚠️ not yet: see replay.py, then label more frames or tune tracker_fish.yaml'}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Tracking quality report")
    ap.add_argument("--csv", required=True, help="Tracking CSV from track_video.py")
    ap.add_argument("--fish-count", type=int, default=None, help="Estimated fish in the tank (est. 50–100)")
    ap.add_argument("--min-track-s", type=float, default=1.0, help="tracks shorter than this are noise (default 1 s)")
    ap.add_argument("--max-jump-bodies", type=float, default=1.0,
                    help="centre move per frame, in box diagonals, that counts as impossible (default 1.0)")
    args = ap.parse_args()

    df = load_csv(args.csv)
    if df.empty:
        raise SystemExit("No tracked fish in this CSV. Check the model path and detector.conf.")
    r = summarize(df, args.fish_count, args.min_track_s, args.max_jump_bodies)
    print_report(r, args.min_track_s, args.max_jump_bodies)


if __name__ == "__main__":
    main()
