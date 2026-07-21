"""
Fast re-clustering from cached embeddings (participant_embeddings.npz) — tune the
cosine-distance threshold without re-embedding. Prints cluster sizes and writes a
montage for visual verification. Usage: python recluster.py <threshold>
Writes participant_clusters.csv + refreshes the npz cluster_ids when accepted.
"""
import os
import sys
import csv
import cv2
import numpy as np
from sklearn.cluster import AgglomerativeClustering
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
YOLO_DS = os.path.join(HERE, "..", "yolo_workspace", "yolo_dataset")
THR = float(sys.argv[1]) if len(sys.argv) > 1 else 0.45

d = np.load(os.path.join(HERE, "participant_embeddings.npz"), allow_pickle=True)
names, labels, embs = d["names"], d["labels"], d["embs"]

cids = AgglomerativeClustering(n_clusters=None, distance_threshold=THR,
                               metric="cosine", linkage="average").fit_predict(embs)
sizes = {}
for c in cids:
    sizes[int(c)] = sizes.get(int(c), 0) + 1
order = sorted(sizes.items(), key=lambda kv: kv[1], reverse=True)
print(f"threshold(cos dist)={THR}  clusters={len(sizes)}")
print("sizes:", order)

# locate base image paths
name2path = {}
for s in ["train", "val"]:
    for c in ["focused", "distracted"]:
        dd = os.path.join(YOLO_DS, s, c)
        if os.path.isdir(dd):
            for f in os.listdir(dd):
                name2path.setdefault(f, os.path.join(dd, f))

by = {}
for nm, c in zip(names, cids):
    by.setdefault(int(c), []).append(nm)
top = [c for c, _ in order[:30]]
cols = 6
fig, axes = plt.subplots(len(top), cols, figsize=(cols * 1.5, len(top) * 1.5))
if len(top) == 1:
    axes = axes.reshape(1, -1)
for r, c in enumerate(top):
    s = by[c][:cols]
    for k in range(cols):
        ax = axes[r, k]; ax.axis("off")
        if k == 0:
            ax.text(-0.1, 0.5, f"C{c}\nn={sizes[c]}", fontsize=7, ha="right", va="center", transform=ax.transAxes)
        if k < len(s):
            ax.imshow(cv2.cvtColor(cv2.imread(name2path[s[k]]), cv2.COLOR_BGR2RGB))
plt.tight_layout()
out = os.path.join(HERE, f"recluster_montage_thr{THR}.jpg")
plt.savefig(out, dpi=110, bbox_inches="tight")
print("montage ->", out)

# persist if 'save' passed as 2nd arg
if len(sys.argv) > 2 and sys.argv[2] == "save":
    no_face = []  # rebuild no-face list from full base minus embedded names
    embedded = set(names.tolist())
    for s in ["train", "val"]:
        for c in ["focused", "distracted"]:
            dd = os.path.join(YOLO_DS, s, c)
            if os.path.isdir(dd):
                for f in os.listdir(dd):
                    if f.startswith("img_") and f not in embedded and f not in [n for n, _ in no_face]:
                        no_face.append((f, c))
    with open(os.path.join(HERE, "participant_clusters.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["img_name", "label", "cluster_id", "has_face"])
        for nm, lb, c in zip(names, labels, cids):
            w.writerow([nm, lb, int(c), 1])
        for nm, lb in no_face:
            w.writerow([nm, lb, -1, 0])
    np.savez(os.path.join(HERE, "participant_embeddings.npz"),
             names=names, labels=labels, embs=embs, cluster_ids=cids)
    print(f"SAVED participant_clusters.csv (threshold {THR})")
