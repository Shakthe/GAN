"""
Build the CONFIRMED real hand-to-face occlusion subset(s) from my visual review
of the top-60 candidates. Decisions are recorded to occlusion_real_labels.csv so
they are auditable and overridable by the user.

Criterion: hand / fingers occluding the LOWER-MID face (chin/mouth/cheek/jaw).
  Tier A = clean hand-on-face, no phone (the Fig-6 pose).
  Tier B = hand/fingers at lower face BUT a phone is also present.
  exclude = phone-to-ear only, or no hand on the face.

All candidates are 'distracted' ground truth (pose is a distracted/bored cue),
so accuracy on the subset == recall on 'distracted' for this pose.
"""
import os
import csv
import shutil

SRC = "../yolo_workspace/yolo_dataset/val/distracted"
RANKED = "occlusion_candidates_ranked.csv"
OUT_LABELS = "occlusion_real_labels.csv"
DST_A = "../yolo_workspace/yolo_dataset_real_occ_A"
DST_B = "../yolo_workspace/yolo_dataset_real_occ_B"

TIER_A = {  # clean hand-on-face, no phone
    "img_000233.jpg": "chin/cheek resting on hand",
    "aug_005022.jpg": "cheek resting on hand",
    "aug_004511.jpg": "fist/hand at mouth",
    "img_000778.jpg": "fingers at mouth/nose",
    "aug_002848.jpg": "palm on cheek",
    "aug_003266.jpg": "palm on cheek/temple",
    "img_001352.jpg": "hand covering cheek",
    "aug_006941.jpg": "both hands on cheeks",
    "aug_002708.jpg": "palm on cheek/jaw",
    "aug_004580.jpg": "both hands on cheeks",
    "aug_006241.jpg": "palm over cheek/face",
    "aug_004408.jpg": "both hands on cheeks",
}
TIER_B = {  # hand/fingers at lower face + phone present
    "aug_001294.jpg": "phone to ear + fingers at mouth",
    "aug_006404.jpg": "phone to ear + hand at chin",
    "img_000814.jpg": "phone to ear + hand cupped at chin",
    "aug_006102.jpg": "phone to ear + fingers at chin",
    "img_000817.jpg": "phone to ear + fingers at mouth",
    "aug_004368.jpg": "phone to ear + fist at mouth",
    "img_000794.jpg": "hand/fist at mouth (phone in other hand)",
    "aug_006221.jpg": "phone to ear + fingers at chin",
}


def build(decisions, dst):
    d_dir = os.path.join(dst, "distracted")
    f_dir = os.path.join(dst, "focused")  # kept empty; eval walks both classes
    os.makedirs(d_dir, exist_ok=True)
    os.makedirs(f_dir, exist_ok=True)
    n = 0
    for fname in decisions:
        s = os.path.join(SRC, fname)
        if os.path.exists(s):
            shutil.copy2(s, os.path.join(d_dir, fname))
            n += 1
        else:
            print(f"  WARNING missing: {fname}")
    return n


# full auditable label file over the top-60
with open(RANKED) as fh:
    ranked = list(csv.DictReader(fh))[:60]
with open(OUT_LABELS, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["rank", "image", "decision", "note"])
    for row in ranked:
        img = row["image"]
        if img in TIER_A:
            w.writerow([row["rank"], img, "tierA", TIER_A[img]])
        elif img in TIER_B:
            w.writerow([row["rank"], img, "tierB", TIER_B[img]])
        else:
            w.writerow([row["rank"], img, "exclude", ""])

na = build(TIER_A, DST_A)
nb = build(TIER_B, DST_B)
print(f"Tier A (clean hand-on-face): {na} images -> {DST_A}")
print(f"Tier B (hand at lower face + phone): {nb} images -> {DST_B}")
print(f"Labels for all 60 candidates -> {OUT_LABELS}")
