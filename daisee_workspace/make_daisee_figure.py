"""
Honest DAiSEE comparison figure: accuracy vs macro-F1 vs per-class recall,
zero-shot vs fine-tuned. Designed to EXPOSE the fine-tune's majority-class
collapse (distracted recall crashing while accuracy rises).
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "daisee_results")
zs = json.load(open(os.path.join(RES, "metrics_daisee_zeroshot.json")))
ft = json.load(open(os.path.join(RES, "metrics_daisee_finetuned.json")))

metrics = ["Accuracy", "Macro-F1", "Distracted recall", "Focused recall"]
def vals(d):
    return [d["accuracy"], d["macro"]["f1"],
            d["per_class"]["distracted"]["recall"], d["per_class"]["focused"]["recall"]]
zsv, ftv = vals(zs), vals(ft)

x = np.arange(len(metrics)); w = 0.38
fig, ax = plt.subplots(figsize=(9, 5))
b1 = ax.bar(x - w/2, zsv, w, label="Zero-shot", color="#4C78A8")
b2 = ax.bar(x + w/2, ftv, w, label="Fine-tuned (10 ep)", color="#E45756")
ax.set_xticks(x); ax.set_xticklabels(metrics)
ax.set_ylim(0, 1.05); ax.set_ylabel("score")
ax.set_title("DAiSEE cross-dataset — zero-shot vs fine-tuned (Test, n=1,784; 95% focused)")
ax.legend()
for b in list(b1) + list(b2):
    ax.annotate(f"{b.get_height():.2f}", (b.get_x() + b.get_width()/2, b.get_height()),
                ha="center", va="bottom", fontsize=9)
ax.text(0.5, -0.16, "Fine-tuning RAISES accuracy but COLLAPSES distracted recall "
        "(0.49 -> 0.05): a degenerate majority-class predictor.",
        transform=ax.transAxes, ha="center", fontsize=8.5, color="#900")
plt.tight_layout()
out = os.path.join(RES, "daisee_zeroshot_vs_finetune.jpg")
plt.savefig(out, dpi=180, bbox_inches="tight")
print(f"saved -> {out}")
