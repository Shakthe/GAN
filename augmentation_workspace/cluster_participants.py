"""
Task 4, step 1 — recover participant identities from the BASE images by face
clustering (there are NO participant folders in this dataset).

Pipeline: YuNet face detection (+5 landmarks) -> SFace aligned 112x112 embedding
-> agglomerative clustering on cosine distance. We deliberately use a LOOSE
threshold: merging two people into one cluster is harmless for a subject-
independent split (the cluster goes wholly to one pool), whereas SPLITTING one
person across clusters risks that person landing in both train and test (leakage).

Source of base images: all `img_*` in yolo_workspace/yolo_dataset (train+val,
both class folders) = the complete 3,019-image base set, with labels = folder.
(The 7,000 aug_ images are NOT used here — augment.py did not record which base
image each aug_ came from, so aug_ images have no traceable identity; Task 4
re-augments per pool from base instead.)

Outputs (in augmentation_workspace/):
  participant_clusters.csv      img_name,label,cluster_id,has_face
  participant_embeddings.npz    cached embeddings + names (for pool assignment)
  cluster_montage_*.jpg         sample faces per cluster for visual verification
  cluster_size_summary.txt
"""
import os
import csv
import cv2
import numpy as np
from sklearn.cluster import AgglomerativeClustering

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "models")
YOLO_DS = os.path.join(HERE, "..", "yolo_workspace", "yolo_dataset")
SPLITS = ["train", "val"]
CLASSES = ["focused", "distracted"]
COS_DIST_THRESHOLD = 0.55   # cosine distance; ~sim 0.45. loose-ish; verify montages.

yunet = cv2.FaceDetectorYN.create(os.path.join(MODELS, "face_detection_yunet_2023mar.onnx"), "", (320, 320))
sface = cv2.FaceRecognizerSF.create(os.path.join(MODELS, "face_recognition_sface_2021dec.onnx"), "")


def gather_base():
    items = {}  # img_name -> (path, label)  (dedupe; an img_ appears once across splits)
    for s in SPLITS:
        for c in CLASSES:
            d = os.path.join(YOLO_DS, s, c)
            if not os.path.isdir(d):
                continue
            for f in os.listdir(d):
                if f.startswith("img_") and f.lower().endswith((".jpg", ".jpeg", ".png")):
                    items.setdefault(f, (os.path.join(d, f), c))
    return sorted(items.items())


def embed(path):
    img = cv2.imread(path)
    if img is None:
        return None
    h, w = img.shape[:2]
    yunet.setInputSize((w, h))
    _, faces = yunet.detect(img)
    if faces is None or len(faces) == 0:
        return None
    faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)  # largest
    aligned = sface.alignCrop(img, faces[0])
    feat = sface.feature(aligned)               # 1x128
    v = feat.flatten().astype(np.float64)
    n = np.linalg.norm(v)
    return v / n if n > 0 else None


base = gather_base()
print(f"base images: {len(base)}")

names, labels, embs, no_face = [], [], [], []
for i, (fname, (path, label)) in enumerate(base):
    e = embed(path)
    if e is None:
        no_face.append((fname, label))
        continue
    names.append(fname); labels.append(label); embs.append(e)
    if (i + 1) % 500 == 0:
        print(f"  embedded {i+1}/{len(base)} ...")

embs = np.vstack(embs)
print(f"embedded (face found): {len(names)}   |   no face (unidentifiable): {len(no_face)}")

clust = AgglomerativeClustering(n_clusters=None, distance_threshold=COS_DIST_THRESHOLD,
                                metric="cosine", linkage="average")
cluster_ids = clust.fit_predict(embs)
n_clusters = len(set(cluster_ids))
print(f"clusters (participants): {n_clusters}")

np.savez(os.path.join(HERE, "participant_embeddings.npz"),
         names=np.array(names), labels=np.array(labels),
         embs=embs, cluster_ids=cluster_ids)

# CSV (faces + no-face rows)
with open(os.path.join(HERE, "participant_clusters.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["img_name", "label", "cluster_id", "has_face"])
    for nm, lb, cid in zip(names, labels, cluster_ids):
        w.writerow([nm, lb, int(cid), 1])
    for nm, lb in no_face:
        w.writerow([nm, lb, -1, 0])

# size summary
sizes = {}
for cid in cluster_ids:
    sizes[int(cid)] = sizes.get(int(cid), 0) + 1
order = sorted(sizes.items(), key=lambda kv: kv[1], reverse=True)
with open(os.path.join(HERE, "cluster_size_summary.txt"), "w") as fh:
    fh.write(f"base images: {len(base)}\nface found: {len(names)}\nno face: {len(no_face)}\n")
    fh.write(f"clusters (participants): {n_clusters}\nthreshold(cos dist): {COS_DIST_THRESHOLD}\n\n")
    fh.write("cluster_id\tsize\n")
    for cid, sz in order:
        fh.write(f"{cid}\t{sz}\n")
print("cluster sizes (top 25):", order[:25])

# montages: up to 6 sample faces for the largest 24 clusters
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
name2path = {f: p for f, (p, _) in base}
name2cluster = {nm: int(cid) for nm, cid in zip(names, cluster_ids)}
by_cluster = {}
for nm in names:
    by_cluster.setdefault(name2cluster[nm], []).append(nm)

top = [cid for cid, _ in order[:24]]
cols = 6
fig, axes = plt.subplots(len(top), cols, figsize=(cols * 1.6, len(top) * 1.6))
if len(top) == 1:
    axes = axes.reshape(1, -1)
for r, cid in enumerate(top):
    samples = by_cluster[cid][:cols]
    for c in range(cols):
        ax = axes[r, c]; ax.axis("off")
        if c == 0:
            ax.text(-0.1, 0.5, f"C{cid}\nn={sizes[cid]}", fontsize=8,
                    ha="right", va="center", transform=ax.transAxes)
        if c < len(samples):
            img = cv2.cvtColor(cv2.imread(name2path[samples[c]]), cv2.COLOR_BGR2RGB)
            ax.imshow(img)
plt.tight_layout()
plt.savefig(os.path.join(HERE, "cluster_montage_top24.jpg"), dpi=110, bbox_inches="tight")
print("montage -> cluster_montage_top24.jpg")
