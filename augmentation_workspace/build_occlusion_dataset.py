"""
Build yolo_dataset_occ/ from the CURRENT yolo_dataset/ split (Task 1, step 3).

- val/ is copied UNCHANGED (never occluded) so accuracy stays comparable to baseline.
- train/ keeps the same image identities. A random ~50% of training images are
  SELECTED for occlusion; occlusion is materialized only when a face is localized
  (DNN res10 -> Haar). If no face is found, the image is left clean (skip), so
  every materialized occlusion is a genuine face occlusion.
- Fully reproducible via a fixed seed and sorted file order.
- Writes: a manifest CSV (per train image: selected / applied / method), a stats
  summary, and a preview grid (original -> occluded) for visual sign-off.

Nothing in the original yolo_dataset/ is modified.
"""

import os
import csv
import shutil
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from occlusion_aug import apply_hand_occlusion

SEED = 42
P_OCC = 0.5
SRC = "../yolo_workspace/yolo_dataset"
DST = "../yolo_workspace/yolo_dataset_occ"
CLASSES = ["focused", "distracted"]
VALID = (".jpg", ".jpeg", ".png")
MANIFEST = "occlusion_train_manifest.csv"
PREVIEW = "occlusion_preview.jpg"

rng = np.random.default_rng(SEED)


def list_images(d):
    return sorted(f for f in os.listdir(d) if f.lower().endswith(VALID))


# --- val: copy unchanged -------------------------------------------------
print("Copying val/ unchanged...")
val_count = 0
for cls in CLASSES:
    src_dir = os.path.join(SRC, "val", cls)
    dst_dir = os.path.join(DST, "val", cls)
    os.makedirs(dst_dir, exist_ok=True)
    for f in list_images(src_dir):
        shutil.copy2(os.path.join(src_dir, f), os.path.join(dst_dir, f))
        val_count += 1
print(f"  val images copied: {val_count}")

# --- train: ~50% selected for occlusion, applied only when face found -----
print("Building train/ with occlusion (select p=0.5, apply only if face found)...")
n_train = 0
n_selected = 0          # chosen for occlusion
n_applied = 0           # occlusion actually materialized (face found)
n_skip_noface = 0       # selected but no face -> left clean
method_counts = {"dnn": 0, "haar": 0}
preview = []            # (orig, occluded, method)

manifest_rows = []
for cls in CLASSES:
    src_dir = os.path.join(SRC, "train", cls)
    dst_dir = os.path.join(DST, "train", cls)
    os.makedirs(dst_dir, exist_ok=True)
    for f in list_images(src_dir):
        n_train += 1
        src_path = os.path.join(src_dir, f)
        dst_path = os.path.join(dst_dir, f)
        selected = rng.random() < P_OCC
        if not selected:
            shutil.copy2(src_path, dst_path)
            manifest_rows.append([cls, f, 0, 0, ""])
            continue

        n_selected += 1
        img = Image.open(src_path).convert("RGB")
        out, meta = apply_hand_occlusion(img, rng=rng, return_meta=True)
        out.save(dst_path, quality=95)

        if meta["applied"]:
            n_applied += 1
            method_counts[meta["method"]] = method_counts.get(meta["method"], 0) + 1
            manifest_rows.append([cls, f, 1, 1, meta["method"]])
            if len(preview) < 8:
                preview.append((np.array(img), np.array(out), meta["method"]))
        else:
            n_skip_noface += 1
            manifest_rows.append([cls, f, 1, 0, "no_face"])

with open(MANIFEST, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["class", "image", "selected", "occlusion_applied", "method"])
    w.writerows(manifest_rows)

# --- preview grid ---------------------------------------------------------
if preview:
    n = len(preview)
    fig, axes = plt.subplots(n, 2, figsize=(6, 3 * n))
    if n == 1:
        axes = axes.reshape(1, 2)
    for i, (orig, occ, method) in enumerate(preview):
        axes[i, 0].imshow(orig); axes[i, 0].axis("off")
        axes[i, 0].set_title(f"original ({method})", fontsize=9)
        axes[i, 1].imshow(occ); axes[i, 1].axis("off")
        axes[i, 1].set_title("occluded (lower face)", fontsize=9)
    plt.tight_layout()
    plt.savefig(PREVIEW, dpi=120, bbox_inches="tight")
    print(f"  preview grid saved -> {PREVIEW}")

# --- summary --------------------------------------------------------------
apply_rate = (100.0 * n_applied / n_selected) if n_selected else 0.0
train_occ_share = (100.0 * n_applied / n_train) if n_train else 0.0
print("\n================ OCCLUSION BUILD SUMMARY ================")
print(f"train images total          : {n_train}")
print(f"  selected for occlusion    : {n_selected}")
print(f"  occlusion APPLIED         : {n_applied}  ({apply_rate:.1f}% of selected)")
print(f"    - via DNN (res10)       : {method_counts.get('dnn', 0)}")
print(f"    - via Haar fallback     : {method_counts.get('haar', 0)}")
print(f"  skipped, no face          : {n_skip_noface}")
print(f"  effective occ share       : {train_occ_share:.1f}% of train")
print(f"val images (unchanged)      : {val_count}")
print(f"manifest                    : {MANIFEST}")
print("=========================================================")
