"""
Reliability diagram (before vs after temperature scaling) for the paper's
calibration section. Uses the cached val probabilities and the SAME held-out
test split + fitted temperature as calibrate.py, so the figure matches the
reported ECE numbers exactly.
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from calibrate import (CACHE, OUTDIR, SEED, CAL_FRAC,
                       temp_scale, ece, stratified_split)

d = np.load(CACHE, allow_pickle=True)
probs, labels = d["probs"], d["labels"]
cal_idx, test_idx = stratified_split(labels, CAL_FRAC, SEED)
pt, lt = probs[test_idx], labels[test_idx]

with open(os.path.join(OUTDIR, "calibration.json")) as fh:
    T = json.load(fh)["temperature"]

N_BINS = 10
bins = np.linspace(0, 1, N_BINS + 1)
centers = (bins[:-1] + bins[1:]) / 2


def bin_stats(p, l):
    conf = p.max(1); pred = p.argmax(1); correct = (pred == l).astype(float)
    accs, confs, counts = [], [], []
    for i in range(N_BINS):
        m = (conf > bins[i]) & (conf <= bins[i + 1])
        counts.append(int(m.sum()))
        accs.append(correct[m].mean() if m.sum() else np.nan)
        confs.append(conf[m].mean() if m.sum() else np.nan)
    return np.array(accs), np.array(confs), np.array(counts)


fig, axes = plt.subplots(1, 2, figsize=(11, 5))
for ax, (title, p) in zip(axes, [("Before (T=1)", pt),
                                  (f"After (T={T:.2f})", temp_scale(pt, T))]):
    accs, confs, counts = bin_stats(p, lt)
    ax.plot([0, 1], [0, 1], "--", color="gray", label="perfect calibration")
    width = 1.0 / N_BINS
    ax.bar(centers, np.nan_to_num(accs), width=width * 0.9, alpha=0.75,
           edgecolor="black", label="accuracy", color="#4C78A8")
    # gap between confidence and accuracy
    ax.bar(centers, np.nan_to_num(confs) - np.nan_to_num(accs),
           bottom=np.nan_to_num(accs), width=width * 0.9, alpha=0.35,
           color="#E45756", edgecolor="#E45756", label="gap (over-confidence)")
    ax.set_title(f"{title}   ECE={ece(p, lt):.4f}", fontsize=12, fontweight="bold")
    ax.set_xlabel("confidence"); ax.set_ylabel("accuracy")
    ax.set_xlim(0.4, 1.0); ax.set_ylim(0.4, 1.02)
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.15)

fig.suptitle("Reliability Diagram — HHO-YOLOv8 (occlusion-aug) attention classifier",
             fontsize=13, fontweight="bold")
plt.tight_layout()
out = os.path.join(OUTDIR, "reliability_diagram.jpg")
plt.savefig(out, dpi=200, bbox_inches="tight")
print(f"saved -> {out}")
