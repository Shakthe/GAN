"""Honest figure: random image-level split vs subject-independent split."""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
rnd = json.load(open(os.path.join(HERE, "task1_results", "metrics_after_occ_cleanval.json")))
sub = json.load(open(os.path.join(HERE, "task4_results", "metrics_subject_indep.json")))

metrics = ["Accuracy", "Macro-F1", "Distracted recall", "Focused recall"]
def v(d): return [d["accuracy"], d["macro"]["f1"],
                  d["per_class"]["distracted"]["recall"], d["per_class"]["focused"]["recall"]]
rv, sv = v(rnd), v(sub)

x = np.arange(len(metrics)); w = 0.38
fig, ax = plt.subplots(figsize=(9, 5))
b1 = ax.bar(x - w/2, rv, w, label="Random image-level split (n=2,004)", color="#4C78A8")
b2 = ax.bar(x + w/2, sv, w, label="Subject-independent split (n=293)", color="#E45756")
ax.set_xticks(x); ax.set_xticklabels(metrics); ax.set_ylim(0, 1.08); ax.set_ylabel("score")
ax.set_title("Random vs subject-independent split — same occlusion+HHO pipeline")
ax.legend(loc="lower left", fontsize=9)
for b in list(b1) + list(b2):
    ax.annotate(f"{b.get_height():.2f}", (b.get_x()+b.get_width()/2, b.get_height()),
                ha="center", va="bottom", fontsize=9)
ax.text(0.5, -0.16, "Subject-independent eval drops accuracy 0.96->0.79 and distracted "
        "recall 0.94->0.27: the random split was optimistic (identity leakage).",
        transform=ax.transAxes, ha="center", fontsize=8.3, color="#900")
plt.tight_layout()
out = os.path.join(HERE, "task4_results", "random_vs_subject_independent.jpg")
plt.savefig(out, dpi=180, bbox_inches="tight")
print("saved ->", out)
