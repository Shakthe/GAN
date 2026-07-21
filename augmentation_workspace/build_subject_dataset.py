"""
Task 4, step 5 — build the subject-independent YOLO dataset from pool_assignment.csv.

TRAIN (train-people): each base image + 2 classical-augmented copies (flip / color
jitter / affine / occasional Gaussian noise, matching augment.py) => ~3x; then the
Task-1 lower-face occlusion is materialized on a random 50% of the train images.
TEST/val (test-people): RAW base images, NOT augmented — the clean, standard
subject-independent evaluation set. (The brief suggested augmenting the test pool
too; raw base is the more defensible eval and avoids near-duplicate inflation. The
reported split ratio is therefore the BASE-image ratio, 88.8/11.2.)

Output: yolo_workspace/yolo_dataset_subject/{train,val}/{focused,distracted}
Reproducible (seed=42). Subjects in train and test are DISJOINT (see assign_pools.py).
"""
import os
import csv
import numpy as np
from PIL import Image
import torchvision.transforms as T

from occlusion_aug import apply_hand_occlusion

HERE = os.path.dirname(os.path.abspath(__file__))
YOLO_DS = os.path.join(HERE, "..", "yolo_workspace", "yolo_dataset")
OUT = os.path.join(HERE, "..", "yolo_workspace", "yolo_dataset_subject")
POOL_CSV = os.path.join(HERE, "pool_assignment.csv")
SEED = 42
N_AUG = 2          # classical-aug copies per train base image (=> 3x with base)
P_OCC = 0.5        # fraction of train images to occlude

rng = np.random.default_rng(SEED)
classical = T.Compose([
    T.RandomHorizontalFlip(p=0.5),
    T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
    T.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.9, 1.1)),
])


def add_noise(img):
    a = np.array(img, dtype=np.float32)
    a = np.clip(a + rng.normal(0, 8.0, a.shape), 0, 255).astype(np.uint8)
    return Image.fromarray(a)


# locate base image paths
name2path = {}
for s in ["train", "val"]:
    for c in ["focused", "distracted"]:
        d = os.path.join(YOLO_DS, s, c)
        if os.path.isdir(d):
            for f in os.listdir(d):
                name2path.setdefault(f, os.path.join(d, f))

rows = list(csv.DictReader(open(POOL_CSV)))
counts = {"train": {"focused": 0, "distracted": 0}, "val": {"focused": 0, "distracted": 0}}


def save(img, split, label, stem):
    d = os.path.join(OUT, split, label)
    os.makedirs(d, exist_ok=True)
    img.save(os.path.join(d, stem + ".jpg"), quality=95)
    counts[split][label] += 1


for r in rows:
    fname, label, pool = r["img_name"], r["label"], r["pool"]
    path = name2path.get(fname)
    if path is None:
        continue
    base = Image.open(path).convert("RGB")
    stem = os.path.splitext(fname)[0]

    if pool == "test":
        save(base, "val", label, stem)          # raw, no augmentation
        continue

    # train pool: base + N_AUG classical copies, then occlude ~50%
    variants = [("orig", base)] + [(f"aug{i}", classical(base)) for i in range(N_AUG)]
    for tag, im in variants:
        if rng.random() < 0.5:                   # match augment.py: noise 50% of the time
            im = add_noise(im) if tag != "orig" else im
        if rng.random() < P_OCC:
            im = apply_hand_occlusion(im, rng=rng)
        save(im, "train", label, f"{stem}_{tag}")

n_tr = counts["train"]["focused"] + counts["train"]["distracted"]
n_va = counts["val"]["focused"] + counts["val"]["distracted"]
print("=========== SUBJECT-INDEPENDENT DATASET ===========")
print(f"TRAIN (augmented, train-people): {n_tr}  "
      f"(focused={counts['train']['focused']} distracted={counts['train']['distracted']})")
print(f"VAL/TEST (raw, test-people):     {n_va}  "
      f"(focused={counts['val']['focused']} distracted={counts['val']['distracted']})")
print(f"train:test = {100*n_tr/(n_tr+n_va):.1f}% : {100*n_va/(n_tr+n_va):.1f}%")
print(f"output: {OUT}")
