"""
Render the top-N occlusion candidates as a few LARGE, legible review sheets
so hand-to-face poses can be judged reliably (the 60-thumbnail sheet is too small).
Reads occlusion_candidates_ranked.csv; writes review_sheet_{k}.jpg (12 imgs each).
"""
import os
import csv
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

VAL_DISTRACTED = "../yolo_workspace/yolo_dataset/val/distracted"
TOPN = 60
PER_SHEET = 12   # 3 cols x 4 rows, large
COLS = 3

with open("occlusion_candidates_ranked.csv") as fh:
    rows = list(csv.DictReader(fh))[:TOPN]

for k in range((len(rows) + PER_SHEET - 1) // PER_SHEET):
    chunk = rows[k * PER_SHEET:(k + 1) * PER_SHEET]
    r_n = (len(chunk) + COLS - 1) // COLS
    fig, axes = plt.subplots(r_n, COLS, figsize=(COLS * 4.2, r_n * 4.2))
    axes = axes.reshape(-1)
    for i, ax in enumerate(axes):
        ax.axis("off")
        if i < len(chunk):
            row = chunk[i]
            img = Image.open(os.path.join(VAL_DISTRACTED, row["image"])).convert("RGB")
            ax.imshow(img)
            ax.set_title(f'#{row["rank"]}  {row["image"]}', fontsize=11)
    plt.tight_layout()
    out = f"review_sheet_{k+1}.jpg"
    plt.savefig(out, dpi=110, bbox_inches="tight")
    print(f"wrote {out} ({len(chunk)} imgs)")
