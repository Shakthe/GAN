"""
Reusable classification metrics evaluator (Task 1).

Runs a trained YOLOv8/YOLO11 classification model over a val/ folder
(class subdirs = ground truth) and computes Accuracy / Precision / Recall /
F1 with scikit-learn. Reports per-class, macro, and weighted averages, plus
the confusion matrix, and saves everything to a JSON so every reported
number is traceable to a file.

Usage:
  python eval_metrics.py --model <best.pt> --val <val_dir> --out <label>
"""

import os
import json
import argparse
import numpy as np
from ultralytics import YOLO
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, confusion_matrix,
)

# YOLO sorts class folders alphabetically: distracted=0, focused=1
CLASSES = ["distracted", "focused"]
VALID = (".jpg", ".jpeg", ".png")


def evaluate(model_path, val_dir, out_label, device="cpu", results_dir="task1_results"):
    model = YOLO(model_path)
    y_true, y_pred = [], []

    for idx, cls in enumerate(CLASSES):
        cdir = os.path.join(val_dir, cls)
        if not os.path.isdir(cdir):
            raise FileNotFoundError(f"Missing class folder: {cdir}")
        imgs = [os.path.join(cdir, f) for f in sorted(os.listdir(cdir))
                if f.lower().endswith(VALID)]
        if not imgs:
            continue  # class not represented in this (sub)set
        for r in model.predict(source=imgs, device=device, verbose=False,
                               batch=64, stream=True):
            pred_name = r.names[r.probs.top1].lower()
            y_true.append(idx)
            y_pred.append(CLASSES.index(pred_name))

    y_true, y_pred = np.array(y_true), np.array(y_pred)
    acc = accuracy_score(y_true, y_pred)

    # per-class
    p, r, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], zero_division=0)
    # averages
    pm, rm, f1m, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0)
    pw, rw, f1w, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    out = {
        "model": model_path,
        "val_dir": val_dir,
        "n_images": int(len(y_true)),
        "accuracy": float(acc),
        "per_class": {
            CLASSES[i]: {"precision": float(p[i]), "recall": float(r[i]),
                          "f1": float(f1[i]), "support": int(sup[i])}
            for i in range(2)
        },
        "macro": {"precision": float(pm), "recall": float(rm), "f1": float(f1m)},
        "weighted": {"precision": float(pw), "recall": float(rw), "f1": float(f1w)},
        "confusion_matrix_rows_true_cols_pred": cm.tolist(),
        "confusion_matrix_labels": CLASSES,
    }

    os.makedirs(results_dir, exist_ok=True)
    out_path = os.path.join(results_dir, f"metrics_{out_label}.json")
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=2)

    print(f"\n===== METRICS [{out_label}] =====")
    print(f"model    : {model_path}")
    print(f"val      : {val_dir}  ({len(y_true)} images)")
    print(f"accuracy : {acc*100:.2f}%")
    print(f"macro    : P={pm*100:.2f}  R={rm*100:.2f}  F1={f1m:.4f}")
    print(f"weighted : P={pw*100:.2f}  R={rw*100:.2f}  F1={f1w:.4f}")
    for i in range(2):
        print(f"  {CLASSES[i]:11s}: P={p[i]*100:.2f}  R={r[i]*100:.2f}  F1={f1[i]:.4f}  n={sup[i]}")
    print(f"confusion (rows=true {CLASSES}, cols=pred): {cm.tolist()}")
    print(f"saved -> {out_path}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True, help="label for the output json")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--results_dir", default="task1_results")
    args = ap.parse_args()
    evaluate(args.model, args.val, args.out, args.device, args.results_dir)
