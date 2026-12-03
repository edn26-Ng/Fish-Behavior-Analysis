# CLAUDE.md — Fish Behavior Analysis

## How to respond
- Answer immediately, no preamble or restating the question.
- State conclusions directly; don't narrate alternatives.
- No filler or hedging. Minimum tokens that stay correct.
- Code or direct answer first; explain only non-obvious details.
- Optimize for ADHD: short sections, bullets, tables, bold key points.

## Keep this file current (standing rule)
- **Every PR that adds or changes a module, config, script or hardware decision must update this file** in the same PR: what it does, how to run it, and any new gotchas.
- Fuller design notes live in `docs/code-environment-organization.md`; update its repo-layout and deferred tables too.

## Project in one paragraph
Hand-labeled video library of tilapia group behavior → train a model that classifies group state → later drive an automated feeder that minimizes feed waste. Pi = capture only for now; the feeder is a purchased, secondary project.

More detail: `docs/project-description.md` (living spec) and `docs/research-notes.md` (literature + budget).

## Labels
1. Resting 2. Hungry 3. Feeding 4. Satiated
Event tag: **Disturbance** (human/lab activity, catches false positives).

## Signals the code must compute
- **Vertical position** of the school (hungry rises, satiated sinks). Needs depth → stereo.
- **Clumping/dispersion**: dispersion around centroid + Delaunay mean edge length (aggregation index).
- **Per-fish kinematics** (a few tracked fish): displacement, speed, acceleration, vertical + horizontal.

## Tank + hardware
- Concrete cylinder, opaque, open top → cameras top-down. Ø ~1.2–1.3 m, depth ~1.2 m, clear water.
- Tilapia, est. 50–100.
- **Camera (current): USB stereo "3D USB Camera"** (USB ID `32e4:0035`): one side-by-side MJPG frame (left | right), up to **3840×1080 @ 60 fps = 1920×1080 per eye**. Replaced the ribbon modules (Nov 2026).
- Planned mount: top-down, ~69 cm (27") above water (water surface is ~29" below the tank rim). **Baseline ≈ 60 mm** (lens gap measured 2 3/8"; confirm with `calibrate_stereo.py`). Short image axis covers ~91 cm of the ~125 cm tank → ~84% of the surface is in frame; two thin edge strips are cut off.
- **Pi:** Raspberry Pi 4 (hostname `Rpifishfeeder`), Raspberry Pi OS 64-bit, controlled over **SSH from a laptop on a phone hotspot** (no monitor/keyboard). Find its IP: `1..14 | % { ping -n 2 -w 1000 "172.20.10.$_" | Out-Null }; arp -a` → MAC starting `dc-a6-32`/`2c-cf-67`/`d8-3a-dd`/`e4-5f-01`.
- ⚠️ The first Pi 4 board has a **dead USB controller** (`lsusb` empty, `dmesg`: `brcm-pcie … link down`, persists after bootloader update) → don't use it for the camera. Always check `lsusb` shows the **VIA Labs hub** first.
- Night recording open: candidate 940 nm IR + NoIR cameras.

## One-command recording (`V1/Capture/rec.sh`) 🟢 use this
Wraps `record_usb.py` in tmux so a recording **keeps going if SSH drops**. On the Pi (`sudo apt install -y tmux` once):
- `./V1/Capture/rec.sh start 20 fish` → 20 min, label `fish` (safe to close SSH right away)
- `./V1/Capture/rec.sh status` → running?, last log lines, newest files, free space
- `./V1/Capture/rec.sh stop` → stop early (file closed cleanly) · `./V1/Capture/rec.sh watch` → live output (detach Ctrl+B, D)
- Log: `recordings/rec.log`. Only one recording at a time.
- **Current goal:** ~20 min of tank footage to label for the fish detector (no feeding protocol yet).

## USB stereo capture (`V1/Capture/record_usb.py`) 🟢 current
Records the USB stereo camera on the Pi; processing is offline.
- **Install (Pi):** `sudo apt install -y ffmpeg v4l-utils python3-yaml git`
- **Check camera:** `lsusb` → `3D USB Camera`; `v4l2-ctl --list-devices` → first node (usually `/dev/video0`) goes in `capture_usb.yaml`.
- **Record:** `python3 V1/Capture/record_usb.py --config V1/configs/capture_usb.yaml --duration 600 --label prefeed` (`--duration 0` = until Ctrl-C)
- **Camera controls** (`--show-controls`): `auto_exposure` (1 manual / 3 auto), `exposure_time_absolute` (100 µs units, ≤333 at 30 fps), `gain` 0–255, `white_balance_automatic`, `white_balance_temperature` 2800–6500 K, `power_line_frequency`.
  - ⚠️ Camera ships at **50 Hz** anti-flicker; config sets **`power_line_frequency: 2` (60 Hz, US)** to avoid light banding.
  - Lock exposure/WB in the lab once lighting is set (commented template in `capture_usb.yaml`).
- **Output per segment** (`recordings/`, gitignored):
  - `…_stereo_seg<K>.mkv`: MJPG copied from the camera, **left half = left eye**
  - `…_ts.txt`: one timestamp per frame (ms from segment start, mkv timecode v2)
  - `…json`: settings, controls, `stream_start_epoch_s`, measured fps. **Frame wall time = `stream_start_epoch_s` + ts/1000**
- **Download (from laptop):** `scp nk693@<pi-ip>:~/Fish-Behavior-Analysis/recordings/* .`
- **Verified on the Pi 4:** `record_usb.py` 60 s at 3840×1080 @ 30 → **1797 frames, 29.94 fps, 654 MB** ✅
- ⚠️ **Storage: ~39 GB/hour at 3840×1080@30** (654 MB/min measured). 64 GB card (48 GB free after OS) holds ~1 h 10 min → **USB SSD needed for multi-hour pre-feed recording**, or drop to 10 fps / 2560×720 for slow pre-feed periods.
- ⚠️ **Each segment starts ~0.6 s near-black** (auto-exposure re-settles when ffmpeg reopens the camera; measured on Nov 23 footage). **Lock exposure** in the lab to avoid it; `extract_frames.py` skips the first 1 s.
- **Gotchas:** stopping with Ctrl-C closes the file cleanly (ffmpeg gets SIGINT). Frame drops are flagged if measured fps < 90% of requested. Download over the hotspot runs ~11 MB/s (≈1 h per hour of footage) → move long recordings with a USB SSD/stick.
- **Long runs over SSH:** run inside `tmux` (`tmux new -s rec`, detach Ctrl+B D, `tmux attach -t rec`); a dropped SSH session otherwise kills the recording.

## Stereo calibration (`V1/Tools/calibrate_stereo.py`) 🟢 v1 committed (center only)
Gets each eye's lens distortion, the baseline and the rectification needed for depth. Runs on the **Pi** (no big download) or a laptop.
- **Current result (`V1/configs/stereo_calib.yaml`, Nov 19 2026, in air, 47 views):** stereo RMS **0.495 px** ✅ · baseline **58.0 mm** ✅ (ruler 60 mm) · rectified focal **648 px**.
  - ⚠️ **Center-only coverage:** board corners reached only x 477–1329 of 1920 (y 81–899). Distortion is solid in the **middle ~45%** of each eye and extrapolated at the left/right edges.
  - **Plan:** use as-is. Redo with an edge sweep **once the camera is mounted in the lab** (board at tank distance, sweep past every edge), or sooner if depth looks wrong near the edges.
- **Pi install:** `sudo apt install -y python3-opencv python3-numpy`. First full-res run on a 2 min video took **>20 min** on the Pi 4; corner search now runs on a half-size image (`--scale 0.5`, ~4× faster) then refines at full res.
- **Resumable:** detections are checkpointed to `<video>.corners.jsonl` as they're found. If it's interrupted (Ctrl-C, SSH drop, **unplugging**), rerun the **same command** and it continues where it stopped. `--fresh` starts over. Progress prints every 50 frames.
- **Run in tmux on the Pi:** `V=$(ls recordings/*calib*seg000.mkv | tail -1); tmux new -d -s calib "python3 -u V1/Tools/calibrate_stereo.py --video $V --square-mm 25 2>&1 | tee -a recordings/calib.log"` → check `tail recordings/calib.log`.
- **Printed board checked:** 10 squares = 9 7/8", 7 squares = 6 7/8" → **25 mm squares, no scaling** (`--square-mm 25`).
- **Board:** `docs/calibration/checkerboard_letter_25mm.pdf` (10×7 squares = **9×6 inner corners**, 25 mm). Print at 100% / Actual size, **measure a square**, glue flat, keep the white border. 11×17 version (35 mm) also there. Never tile sheets.
- **Record (Pi, camera still):** `python3 V1/Capture/record_usb.py --duration 90 --label calib` while moving the board slowly through all **9 image zones**, ~50/75/100 cm, with tilts, pausing ~1 s per pose, fully inside **both** eyes.
- **Run:** `python V1/Tools/calibrate_stereo.py --video <…calib…seg000.mkv> --square-mm <measured>`
- **Output:** `V1/configs/stereo_calib.yaml` (K/D per eye, R/T, R1 R2 P1 P2 Q, `baseline_mm`, RMS, 3×3 coverage) + `stereo_calib_check.jpg` (rectified pair with horizontal lines, gitignored).
- **Pass:** stereo RMS < ~1 px · baseline ≈ ruler-measured lens gap · no empty coverage zones in either eye. Commit the YAML once it passes.
- **Coverage counts the board's *center*.** To reach edge zones, hold the board farther (80–100 cm) so it's small, and sweep **past** each edge; frames with the board cut off are skipped automatically. Check reach: corner x should span ~<200 to >1700.
- **Pi `git pull` after this file is committed:** if the Pi made its own copy, move it first (`mv V1/configs/stereo_calib.yaml ~/`), or pull fails on the untracked file.
- **Gotchas:** calibration is **in air**; underwater depth needs a refraction correction (bucket test still to do). Recalibrate if the camera is dropped or anything on it changes. Uses OpenCV's rational distortion model (wide lenses). Verified on synthetic stereo video: recovered a 60.0 mm baseline exactly.

## Fish tracking (`V1/Training/fish_tracking_colab.ipynb`) 🟡 frames ready, labeling in CVAT
**Labeling = CVAT** (Evan's workflow, `docs/labeling-rules.md`). Training/pre-label/tracking = one Colab notebook on a free GPU. Repo is public → it clones `main`.
- **Detector goal = group behaviour:** reliable on the fish it finds (~20–30 boxed per frame), not every fish.
- **Stereo plan:** train on the **left eye only**; then run the same detector on left and right **separately** (two instances, `--eye left|right`); depth from matching them later.
- **Frames:** left eye every 3 s, de-glared + masked. **Done for Nov 23 footage: 202 frames in laptop `Downloads/fish_frames/session1/`** (the two `_f000000` frames are near-black: leave them unboxed in CVAT → skipped in training) (extracted locally with `extract_frames.py`; seek-based, resumable).
- **CVAT:** task, labels `fish` (+ optional `ignore`), upload frames, *Advanced → Segment size 50* (jobs of 50). Box rules: head+body or most of silhouette → box; unreadable black-mass clump or VERY bad glare → don't (optional `ignore` box). Export **YOLO 1.1, no images** (free plan) → Drive `fish/cvat/`; images come from `fish/frames_session1.zip`.
- **Colab:** Drive `fish/` (`cvat/` exports, `videos/` for tracking). *Runtime → T4 GPU*. **A** every session.
  - **C. Train:** `cvat_to_yolo.py` (all exports; empty frames = unlabeled → skipped; `ignore` boxes greyed out; ~80/20 split in time blocks) → YOLOv8n **imgsz 1280**, `flipud` → `fish/models/tilapia_v1.pt`. Ready when recall + mAP50 ≳ 0.8.
  - **D. Pre-label:** `prelabel.py` → `fish/prelabel_cvat.zip` (YOLO 1.1) → CVAT *Upload annotations* → fix → export → retrain. Repeat.
  - **E. Track:** per video and eye (`EYES`): `track_video.py` → `track_report.py` → `replay.py` overlay → Drive `fish/tracks/`. `MAX_S = 60` quick test.
- **Pass:** report verdict ✅ (typical track ≥ 10 s, extra long-lived IDs ≤ 25% of fish in view per minute, ≥ 80% of detections in tracks ≥ 1 s, ~0 impossible jumps) **and** the overlay shows fish keeping their ID through crossings.
- **First real footage (Nov 23, `…_tank1_stereo_seg001/002.mkv`, 2 × 5 min, 30 fps, laptop Downloads):** whole tank in frame (camera higher than the planned 27"), ~60–80 fish, fish ~80–160 px long. Net covers only the tank edges (doesn't block fish). Inflow glare top-right (to reduce later; box fish in glare if identifiable, skip only VERY bad glare). People beside the tank are masked. No `_ts.txt` downloaded → file fps (30) is used.
- **Then:** speed/accel (`features`), then stereo depth (needs rectification from `stereo_calib.yaml` + refraction correction).

## Tracking pipeline (`V1/Tools/track_video.py`, config `V1/configs/pipeline.yaml`) 🟢
- `python V1/Tools/track_video.py --config V1/configs/pipeline.yaml --video <rec.mkv> --out runs/tracks/x.csv [--max-seconds 60] [--model <pt>]`
- **Stereo recordings:** `source.eye: left` crops the left half → CSV pixels are **left-eye** pixels. `replay.py --eye` must match.
- **Timing:** `FileSource` reads `<video>_ts.txt` (record_usb.py) → real per-frame timestamps + fps; falls back to file fps.
- **Detector:** `models/tilapia_v1.pt` (gitignored, copy from Drive `fish/models/`), `imgsz: 1280` must match training, `conf: 0.1` on purpose (tracker's 2nd pass uses weak boxes).
- **Tracker (`tracker_fish.yaml`):** BoT-SORT, `gmc_method: none` (fixed camera), `track_buffer: 60` (2 s @ 30 fps), re-ID off. Tune **one setting at a time**, judged by `track_report.py`.
- **De-glare (`preprocess.deglare`, `V1/Data_Pipeline/deglare.py`) 🟢 on:** surface glare flickers, fish don't → inside bright + colourless areas each pixel takes its **darkest value over 5 frames** (±67 ms). Sparkle disappears, fish under it show through; rest of the frame untouched.
  - Applied **identically** in `extract_frames.py` (labeling) and `track_video.py` (tracking). Changing `window`/`v_min`/`s_max` = re-extract frames + retrain.
  - Can't fix: constant white foam under the inflow, pixels blown out in all 5 frames. Spatial contrast (CLAHE, highlight compression) was tested and made glare **worse**.
  - Cost ~40 ms/frame on CPU. Real fix stays physical: polarizing filter, calmer inflow, locked exposure.
- **Tank mask (`preprocess.tank_mask`):** circle, outside → black. **Set: center (935, 520), r 500 px** (left eye, Nov 23 tank1 footage). Re-measure if the camera moves; training and tracking must use the same mask. Keep `crop_to_mask: false`.
- **`track_report.py --csv … --fish-count 75`:** fish/frame, unique IDs, IDs ≥ 1 s, extra IDs/min, typical track length (per detection, so junk 2-frame IDs don't hide good tracks), gaps, impossible jumps (> 1 box diagonal/frame) + verdict.
- **`replay.py --video … --csv … --out x.mp4 --no-display`:** boxes, IDs, 30-frame trails; stops at the CSV's last frame.
- **Verified** end to end on a synthetic stereo `.mkv` + `_ts.txt` (extract → train → prelabel → track → report → replay; CPU 12 fps at imgsz 640). Not yet on real fish.
- **Gotchas:** needs `lap` (in `requirements.txt` + notebook). A weak early model makes many 2–5-frame junk IDs; drop tracks < 1 s before features. More labels fix this before tracker tuning does.

## CVAT ↔ YOLO (`V1/Tools/cvat_to_yolo.py`, `V1/Tools/prelabel.py`) 🟢
- `python V1/Tools/cvat_to_yolo.py --export a.zip b.zip [--images frames/] --out datasets/fish_v1` → `data.yaml` for training. Reads YOLO 1.1 or Ultralytics exports; label `fish` → class 0; labels containing ignore/clump/glare → greyed out.
- `python V1/Tools/prelabel.py --model models/tilapia_v1.pt --images frames/ --out prelabel_cvat.zip` → CVAT-importable YOLO 1.1 (`--format yolo` for a plain folder).
- Image names must match the frames uploaded to CVAT (`<video stem>_f<frame>.jpg`).
- **Free CVAT can't export images** → export **YOLO 1.1 without images**; training takes the images from Drive `fish/frames_session1.zip` (uploaded, 202 frames). Checked on the first real export (3 frames, ~41 boxes/frame). Under 5 labeled frames → validates on train.

## Labeling frames (`V1/Tools/extract_frames.py`) 🟢
Pulls spaced, non-duplicate frames from recordings for YOLO box labeling.
- `python V1/Tools/extract_frames.py --video recordings/*fish*.mkv --out datasets/frames/session1 --interval 3`
- Saves the **left eye** by default (`--eye right|full`); skips near-identical frames (`--min-diff`, default 2). ~20 min @ 3 s → ≤400 frames.
- `--config V1/configs/pipeline.yaml` applies its `preprocess:` section (de-glare + tank mask) so training matches tracking. FPS comes from the `_ts.txt` sidecar, else the file.
- **Skips the first 1 s of each video** (`--skip-start`): the recorder restarts ffmpeg every segment, the camera's auto-exposure resets and the first ~17 frames (~0.6 s) are near-black. Frame names keep the same grid (`_f000090`, `_f000180`, …).
- **Seeks** to each target frame (fast for MJPG) and is **resumable**: existing outputs are skipped, so just rerun if interrupted. On the laptop's Claude shell, runs of >3 min must be split (rerun continues).
- `datasets/` is gitignored.

## Ribbon-camera capture (`V1/Capture/record.py`) ⚪ not in use
For the Camera Module 3 (picamera2) setup that was replaced by the USB stereo camera. Kept in case CSI cameras return.
Records on the Pi; all processing happens offline on a laptop.
- **Install (Pi):** `sudo apt install -y python3-picamera2 python3-yaml ffmpeg git`. picamera2 is apt-only; a venv needs `--system-site-packages`.
- **Cable:** Pi 4 uses the standard **15-pin** ribbon (ships with the camera, 200 mm). The 22-pin "Pi 5" cables do **not** fit a Pi 4. A 27" mount needs a longer 15-pin cable or the Pi mounted on the frame.
- **Check camera:** `rpicam-hello --list-cameras` → should list `imx708_wide`.
- **Record:** `python3 V1/Capture/record.py --config V1/configs/capture.yaml --duration 60 --label test`
  - `--duration 0` = until Ctrl-C. `--cameras 0 1` = stereo (**Pi 5 only**; Pi 4 has one port).
- **Output per segment, per camera** (in `recordings/`, gitignored):
  - `<stamp>_<label>_cam<N>_seg<K>.mp4`: H.264, 1536×864 @ 30 fps (binned mode = full wide FOV)
  - `…_frames.csv`: one row per **encoded** frame (`frame, sensor_ts_us, wall_time`). Rows == video frames. Use `sensor_ts_us` to pair stereo frames (no hardware sync).
  - `…json`: settings + the locked exposure / gain / white balance
- **Behavior:** auto-exposure settles for `warmup_s`, then exposure, gain and white balance are **locked** for the session; focus is fixed (`lens_position` in dioptres). New file every `segment_s`; stops when free disk < `min_free_gb`.
- **Download:** `scp <user>@<pi>.local:~/Fish-Behavior-Analysis/recordings/* .` Cornell Wi-Fi often blocks `.local`/device SSH → use a phone hotspot or a USB stick.
- **Defaults (`# DEFAULT:` in `capture.yaml`):** `cameras: [0]`, `fps: 30`, `exposure_us/analogue_gain: null`, `lens_position: 1.0`.
- **Gotchas:** mp4 container timestamps come from ffmpeg's wall clock; for kinematics trust `_frames.csv`. Hardware-tested only against a mock so far; verify on the Pi.

## Webcam demo (original plan; superseded by the tank pipeline above)
Modules must stay separate and swappable:

| Module | Demo | Final |
|---|---|---|
| Source | Laptop webcam (OpenCV) | Pi stereo cams / recorded files |
| Detector | YOLOv8n pretrained COCO | YOLOv8 fine-tuned on tilapia |
| Tracker | BoT-SORT (Ultralytics built-in) | Same, or FishSort if code released |
| Features | Per-ID speed/accel + group dispersion | + stereo depth |
| Logger | CSV + raw video | + labels |

### Stages (each has a pass check)
1. **Env**: Python 3.10+, venv, `ultralytics opencv-python numpy pandas scipy`. ✅ webcam window + FPS shown.
2. **Detection**: YOLOv8n on `person` / handheld object. ✅ stable boxes, ≥15 FPS on laptop.
3. **Tracking**: `persist=True`, BoT-SORT. Stress-test occlusion + crossings. ✅ count ID switches.
4. **Features**: centroid history per ID → finite differences. **Smooth before differentiating** (Savitzky–Golay). Group dispersion + Delaunay edge length. Overlay on screen. ✅ values rise with motion.
5. **Logging**: per-frame CSV (timestamp, frame, id, bbox, cx, cy, speed, accel, group metrics) + raw video at full FPS. ✅ replay matches CSV.
6. **Fish video**: COCO has no fish → label ~300–500 frames (DarkLabel/CVAT/Roboflow), fine-tune YOLOv8n. ✅ works on held-out clip.
7. **Pi port**: Picamera2 source. Pi records, laptop processes offline (YOLO on Pi CPU is only a few FPS).

### Gotchas
- Speed is px/frame → convert with FPS (time) and in-water calibration (cm). Top-down pixel scale changes with depth.
- ID switches create fake acceleration spikes → drop/flag tracks shorter than N frames.
- Keep full-frame-rate video even though labels are sparse (~every 3 s); kinematics need consecutive frames.

## Conventions
- Work on feature branches; PRs into `main`.
- Config (source, model, tracker, thresholds) in a YAML/CLI args, not hard-coded.
- Don't commit video, model weights, or datasets; use `.gitignore` and document where they live.
