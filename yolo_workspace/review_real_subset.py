"""
Assemble a human-reviewable folder for the manually-labelled real hand-to-face
subset: copy the picked images into tierA/ tierB/, run BOTH models on each, and
render annotated sheets (my note + ground truth + before/after predictions).
Also writes predictions.csv. Lets the user audit both the labelling and the
per-image classification.
"""
import os
import csv
import shutil
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ultralytics import YOLO

SRC = "yolo_dataset/val/distracted"
OUT = "task1_results/real_subset_review"
BEFORE = "../runs/classify/student_attention/hho_optimized_run/weights/best.pt"
AFTER = "../runs/classify/student_attention/hho_occlusion_run/weights/best.pt"

TIER_A = {
    "img_000233.jpg": "chin/cheek resting on hand", "aug_005022.jpg": "cheek resting on hand",
    "aug_004511.jpg": "fist/hand at mouth", "img_000778.jpg": "fingers at mouth/nose",
    "aug_002848.jpg": "palm on cheek", "aug_003266.jpg": "palm on cheek/temple",
    "img_001352.jpg": "hand covering cheek", "aug_006941.jpg": "both hands on cheeks",
    "aug_002708.jpg": "palm on cheek/jaw", "aug_004580.jpg": "both hands on cheeks",
    "aug_006241.jpg": "palm over cheek/face", "aug_004408.jpg": "both hands on cheeks",
}
TIER_B = {
    "aug_001294.jpg": "phone2ear + fingers at mouth", "aug_006404.jpg": "phone2ear + hand at chin",
    "img_000814.jpg": "phone2ear + hand at chin", "aug_006102.jpg": "phone2ear + fingers at chin",
    "img_000817.jpg": "phone2ear + fingers at mouth", "aug_004368.jpg": "phone2ear + fist at mouth",
    "img_000794.jpg": "hand/fist at mouth", "aug_006221.jpg": "phone2ear + fingers at chin",
}

m_before, m_after = YOLO(BEFORE), YOLO(AFTER)


def pred(model, path):
    r = model.predict(source=path, device="cpu", verbose=False)[0]
    return r.names[r.probs.top1].lower(), r.probs.top1conf.item() * 100


def do_tier(name, decisions):
    tdir = os.path.join(OUT, name)
    os.makedirs(tdir, exist_ok=True)
    rows = []
    for fname, note in decisions.items():
        src = os.path.join(SRC, fname)
        if not os.path.exists(src):
            print(f"  missing {fname}"); continue
        shutil.copy2(src, os.path.join(tdir, fname))
        bp, bc = pred(m_before, src)
        ap, ac = pred(m_after, src)
        rows.append((fname, note, bp, bc, ap, ac))

    # annotated sheet
    cols = 3
    r_n = (len(rows) + cols - 1) // cols
    fig, axes = plt.subplots(r_n, cols, figsize=(cols * 4.2, r_n * 4.6))
    axes = axes.reshape(-1)
    for i, ax in enumerate(axes):
        ax.axis("off")
        if i < len(rows):
            fname, note, bp, bc, ap, ac = rows[i]
            ax.imshow(Image.open(os.path.join(tdir, fname)).convert("RGB"))
            bok = "OK" if bp == "distracted" else "WRONG"
            aok = "OK" if ap == "distracted" else "WRONG"
            ax.set_title(
                f"{fname}\n[{note}]\nGT: distracted\n"
                f"BEFORE: {bp} {bc:.0f}% ({bok})\n"
                f"AFTER:  {ap} {ac:.0f}% ({aok})",
                fontsize=8,
                color=("black" if bok == "OK" and aok == "OK" else "red"))
    plt.tight_layout()
    sheet = os.path.join(OUT, f"review_{name}.jpg")
    plt.savefig(sheet, dpi=115, bbox_inches="tight")
    print(f"{name}: {len(rows)} imgs -> {tdir}  sheet -> {sheet}")
    return rows


os.makedirs(OUT, exist_ok=True)
all_rows = []
for tier, dec in [("tierA", TIER_A), ("tierB", TIER_B)]:
    for row in do_tier(tier, dec):
        all_rows.append((tier,) + row)

with open(os.path.join(OUT, "predictions.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["tier", "image", "my_note", "ground_truth",
                "before_pred", "before_conf", "after_pred", "after_conf"])
    for tier, fname, note, bp, bc, ap, ac in all_rows:
        w.writerow([tier, fname, note, "distracted", bp, f"{bc:.1f}", ap, f"{ac:.1f}"])
print(f"\npredictions.csv + folders under {OUT}/")
