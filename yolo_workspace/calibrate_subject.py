"""
Task 4, step 8 — re-run Task-2 calibration on the FINAL combined model
(occlusion-aware augmentation + subject-independent split).

Same method as calibrate.py (temperature scaling, ECE, uncertainty band at tau=0.80),
but on the subject-independent model + its held-out test-people set. NOTE: that test
set is small (293 imgs, 209 focused / 84 distracted); we stratified-split it into
calibration / test halves, so each is ~146 — ECE/threshold numbers here are noisy and
must be reported with that caveat.
"""
import os
import json
import numpy as np
from scipy.optimize import minimize_scalar
from calibrate import temp_scale, ece, nll, stratified_split  # reuse Task-2 functions

MODEL = "../runs/classify/student_attention/hho_subject_indep_run/weights/best.pt"
VAL = "yolo_dataset_subject/val"
CLASSES = ["distracted", "focused"]
VALID = (".jpg", ".jpeg", ".png")
OUTDIR = "task4_results"
CACHE = os.path.join(OUTDIR, "subject_val_probs.npz")
SEED = 42
os.makedirs(OUTDIR, exist_ok=True)

if not os.path.exists(CACHE):
    from ultralytics import YOLO
    model = YOLO(MODEL)
    probs, labels = [], []
    for idx, c in enumerate(CLASSES):
        cdir = os.path.join(VAL, c)
        imgs = [os.path.join(cdir, f) for f in sorted(os.listdir(cdir)) if f.lower().endswith(VALID)]
        for r in model.predict(source=imgs, device="cpu", verbose=False, batch=64, stream=True):
            probs.append(r.probs.data.cpu().numpy().astype(np.float64)); labels.append(idx)
    np.savez(CACHE, probs=np.array(probs), labels=np.array(labels))

d = np.load(CACHE)
probs, labels = d["probs"], d["labels"]
cal_idx, test_idx = stratified_split(labels, 0.5, SEED)
pc, lc, pt, lt = probs[cal_idx], labels[cal_idx], probs[test_idx], labels[test_idx]

T = float(minimize_scalar(nll, bounds=(0.3, 6.0), args=(pc, lc), method="bounded").x)
out = {
    "model": MODEL, "n_total": int(len(labels)),
    "n_cal": int(len(cal_idx)), "n_test": int(len(test_idx)),
    "temperature": T,
    "test_accuracy": float((pt.argmax(1) == lt).mean()),
    "ece_before": float(ece(pt, lt)), "ece_after": float(ece(temp_scale(pt, T), lt)),
    "nll_before": float(nll(1.0, pt, lt)), "nll_after": float(nll(T, pt, lt)),
    "caveat": "held-out test only ~146 imgs; ECE noisy.",
}
ptc = temp_scale(pt, T); conf = ptc.max(1); pred = ptc.argmax(1)
keep = conf >= 0.80
out["uncertain_frac_tau080"] = float((~keep).mean())
out["confident_acc_tau080"] = float((pred[keep] == lt[keep]).mean()) if keep.sum() else None
json.dump(out, open(os.path.join(OUTDIR, "calibration_subject.json"), "w"), indent=2)
print(json.dumps(out, indent=2))
