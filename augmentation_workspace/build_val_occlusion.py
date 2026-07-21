"""
Task 1, step 4 (synthetic part): build a synthetic-occlusion test subset.

Applies the SAME hand-to-face occlusion transform to the clean val images
(where a face is localized). Produces two parallel folders holding the SAME
image identities:
  - val_synthocc/        : occluded versions
  - val_synthocc_clean/  : the corresponding clean originals

This lets us measure, for BOTH models (before = aug+HHO, after = +occlusion),
accuracy on identical images clean vs synthetically occluded — i.e. robustness
to lower-face occlusion. Clearly labelled 'synthetic' (vs the manually-confirmed
real subset).
"""

import os
import shutil
import numpy as np
from PIL import Image

from occlusion_aug import apply_hand_occlusion

SEED = 123
SRC = "../yolo_workspace/yolo_dataset/val"
OCC = "../yolo_workspace/yolo_dataset_val_synthocc"
CLEAN = "../yolo_workspace/yolo_dataset_val_synthocc_clean"
CLASSES = ["focused", "distracted"]
VALID = (".jpg", ".jpeg", ".png")

rng = np.random.default_rng(SEED)

n_total = 0
n_occ = 0
per_class = {}
for cls in CLASSES:
    src_dir = os.path.join(SRC, cls)
    occ_dir = os.path.join(OCC, cls)
    clean_dir = os.path.join(CLEAN, cls)
    os.makedirs(occ_dir, exist_ok=True)
    os.makedirs(clean_dir, exist_ok=True)
    c_occ = 0
    for f in sorted(os.listdir(src_dir)):
        if not f.lower().endswith(VALID):
            continue
        n_total += 1
        img = Image.open(os.path.join(src_dir, f)).convert("RGB")
        out, meta = apply_hand_occlusion(img, rng=rng, return_meta=True)
        if not meta["applied"]:
            continue  # no face -> not part of the occlusion subset
        out.save(os.path.join(occ_dir, f), quality=95)
        shutil.copy2(os.path.join(src_dir, f), os.path.join(clean_dir, f))
        n_occ += 1
        c_occ += 1
    per_class[cls] = c_occ

print("=== SYNTHETIC OCCLUSION VAL SUBSET ===")
print(f"val images scanned : {n_total}")
print(f"occluded subset    : {n_occ}  (face localized)")
for cls in CLASSES:
    print(f"  {cls:11s}: {per_class[cls]}")
print(f"occluded dir       : {OCC}")
print(f"clean-pair dir     : {CLEAN}")
