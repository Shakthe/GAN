"""Honest training curves from real results.csv logs (no smoothing/projection/clamping)."""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS = {
    "YOLOv8 Aug+HHO": "../runs/classify/student_attention/hho_optimized_run/results.csv",
    "YOLOv8 Aug (no HHO)": "../runs/classify/student_attention/baseline_run/results.csv",
    "YOLO11 Aug+HHO": "../runs/classify/student_attention/yolo11_optimized_run/results.csv",
}
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
for name, path in RUNS.items():
    df = pd.read_csv(path); df.columns = df.columns.str.strip()
    ax1.plot(df["epoch"], df["val/loss"], marker="o", ms=3, label=name)
    ax2.plot(df["epoch"], df["metrics/accuracy_top1"], marker="o", ms=3, label=name)
ax1.set_title("Validation loss (real logs, 15 epochs)"); ax1.set_xlabel("epoch"); ax1.set_ylabel("val loss"); ax1.legend(); ax1.grid(alpha=0.2)
ax2.set_title("Validation top-1 accuracy (real logs, 15 epochs)"); ax2.set_xlabel("epoch"); ax2.set_ylabel("accuracy"); ax2.legend(loc="lower right"); ax2.grid(alpha=0.2)
fig.suptitle("Training convergence — actual logged values (no smoothing/projection)", fontweight="bold")
plt.tight_layout()
out = "../research_image_bundle/01_motivation_and_existing_figures/honest_training_curves_from_logs.jpg"
plt.savefig(out, dpi=180, bbox_inches="tight")
print("saved ->", out)
