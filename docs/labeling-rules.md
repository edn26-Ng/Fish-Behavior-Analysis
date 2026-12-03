# Fish labeling rules (CVAT)

Agreed lab workflow (Evan + Nick, Dec 2026). The detector's job is **group behaviour**: it must be
reliable on the fish it does find, then their movement is generalized to the school. It does **not**
need to find every fish.

## Frames
- **One eye only (left)** for labeling and training. The trained detector is then run on the left
  and right eye **separately** (two instances of the same model); depth comes from matching them.
- One frame every **3 s**, de-glared + tank-masked (`extract_frames.py --config V1/configs/pipeline.yaml`).
  10 min of video → ~200 frames.

## CVAT setup
1. New task → labels: **`fish`** (required), **`ignore`** (optional, see below).
2. Upload the frame images.
3. *Advanced configuration → **Segment size: 50*** → the task is split into jobs of 50 frames, so
   labeling can be done one batch at a time.
4. Export when a job is done: *Actions → Export task dataset → **YOLO 1.1***, **without** images (free CVAT can't export them; training takes the images from Drive `fish/frames_session1.zip`).
   Frames with no boxes are treated as "not labeled yet" and skipped in training.

## Boxing rules
| Situation | Box? |
|---|---|
| Head **and** body visible, or **most of the silhouette** identifiable | **Yes**: tight box, head to tail tip |
| Fish under glare/ripple but still identifiable | **Yes** |
| Clump so dense it's a **black mass**, no individual fish identifiable | **No** (optionally one `ignore` box around the mass) |
| **Very** bad glare or ripple, fish not identifiable | **No** (optionally `ignore` box around the patch) |
| Partly outside the tank mask / mostly hidden | No |

- Expect **~20–30 boxes per frame**, varying a lot.
- **Be consistent.** An identifiable fish left unboxed teaches the model "this is not a fish".
  When you skip an area on purpose, an **`ignore`** box tells training to grey that area out instead
  (`V1/Tools/cvat_to_yolo.py`), so the model isn't punished for fish nobody could box.

## Loop
1. Box the first 50-frame job → export → train (notebook C).
2. Model pre-labels the remaining frames (notebook D → `prelabel_cvat.zip` → CVAT *Upload annotations → YOLO 1.1*).
3. Check/fix the model's "practice" frames job by job → export → retrain. Repeat until recall + mAP50 ≳ 0.8.
