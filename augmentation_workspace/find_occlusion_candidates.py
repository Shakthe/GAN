"""
Task 1, step 4 (real part): surface candidate REAL hand-to-face images from the
val (test) set for manual confirmation.

We have no per-image occlusion metadata, and reliably auto-detecting "a hand
resting on the face" is itself hard. So this only RANKS candidates for a human
to confirm -- it does not decide. Heuristic: within the 'distracted' val images
(hand-resting-on-face is a distracted pose), locate the face (DNN res10) and
measure the skin-pixel fraction in a "hand zone" beside/below the lower face.
A hand/forearm resting there raises that fraction. Rank descending, take top-N.

Output:
  - occlusion_candidates_ranked.csv   (all distracted val imgs + score)
  - occlusion_candidates_sheet.jpg    (top-N thumbnails, numbered + filename)
The user marks which are genuine hand-to-face; those filenames become the
confirmed real occlusion subset.
"""

import os
import csv
import cv2
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from occlusion_aug import _detect_face

VAL_DISTRACTED = "../yolo_workspace/yolo_dataset/val/distracted"
TOPN = 60
VALID = (".jpg", ".jpeg", ".png")


def skin_mask(bgr):
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    lower = np.array([0, 133, 77], dtype=np.uint8)
    upper = np.array([255, 173, 127], dtype=np.uint8)
    return cv2.inRange(ycrcb, lower, upper)


def hand_zone_score(arr_rgb):
    """Skin fraction in a band beside/below the lower face. None if no face."""
    face, _ = _detect_face(arr_rgb)
    if face is None:
        return None
    fx, fy, fw, fh = [float(v) for v in face]
    H, W = arr_rgb.shape[:2]
    x0 = int(max(0, fx - 0.4 * fw)); x1 = int(min(W, fx + 1.4 * fw))
    y0 = int(max(0, fy + 0.6 * fh)); y1 = int(min(H, fy + 1.5 * fh))
    if x1 <= x0 or y1 <= y0:
        return None
    zone = cv2.cvtColor(arr_rgb[y0:y1, x0:x1], cv2.COLOR_RGB2BGR)
    m = skin_mask(zone)
    return float(m.mean() / 255.0)


rows = []
files = sorted(f for f in os.listdir(VAL_DISTRACTED) if f.lower().endswith(VALID))
print(f"Scoring {len(files)} distracted val images...")
for f in files:
    arr = np.array(Image.open(os.path.join(VAL_DISTRACTED, f)).convert("RGB"))
    s = hand_zone_score(arr)
    rows.append((f, s if s is not None else -1.0))

rows.sort(key=lambda r: r[1], reverse=True)

with open("occlusion_candidates_ranked.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["rank", "image", "hand_zone_skin_fraction", "true_class"])
    for i, (f, s) in enumerate(rows, 1):
        w.writerow([i, f, f"{s:.4f}", "distracted"])

top = rows[:TOPN]
cols = 6
r_n = (len(top) + cols - 1) // cols
fig, axes = plt.subplots(r_n, cols, figsize=(cols * 2.2, r_n * 2.2))
axes = np.array(axes).reshape(-1)
for i, ax in enumerate(axes):
    ax.axis("off")
    if i < len(top):
        f, s = top[i]
        img = Image.open(os.path.join(VAL_DISTRACTED, f)).convert("RGB")
        ax.imshow(img)
        ax.set_title(f"#{i+1} {f}\nskin={s:.2f}", fontsize=6)
plt.tight_layout()
plt.savefig("occlusion_candidates_sheet.jpg", dpi=130, bbox_inches="tight")
print(f"Top {TOPN} candidates -> occlusion_candidates_sheet.jpg")
print("Full ranking       -> occlusion_candidates_ranked.csv")
