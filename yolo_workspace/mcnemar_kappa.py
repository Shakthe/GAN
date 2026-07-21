"""
Fix-3 items 1 & 2: paired per-image predictions on the 2,004-image val set for
each model -> Cohen's kappa (model vs ground truth) + McNemar's test between model
pairs. All real, traceable. Saves paired predictions so McNemar's is reproducible.
"""
import os, json, itertools
import numpy as np
from ultralytics import YOLO
from sklearn.metrics import cohen_kappa_score, accuracy_score
from scipy.stats import chi2, binomtest

VAL = "yolo_dataset/val"
CLASSES = ["distracted", "focused"]
VALID = (".jpg", ".jpeg", ".png")
OUT = "task5_stats"
os.makedirs(OUT, exist_ok=True)

MODELS = {
    "proposed_aug_hho":  "../runs/classify/student_attention/hho_optimized_run/weights/best.pt",
    "baseline_noaug":    "../runs/classify/student_attention/baseline_noaug_run/weights/best.pt",
    "aug_no_hho":        "../runs/classify/student_attention/baseline_run/weights/best.pt",
    "yolo11_aug_hho":    "../runs/classify/student_attention/yolo11_optimized_run/weights/best.pt",
    "occlusion":         "../runs/classify/student_attention/hho_occlusion_run/weights/best.pt",
}

# fixed image order + ground truth
files, y_true = [], []
for idx, c in enumerate(CLASSES):
    for f in sorted(os.listdir(os.path.join(VAL, c))):
        if f.lower().endswith(VALID):
            files.append(os.path.join(VAL, c, f)); y_true.append(idx)
y_true = np.array(y_true)
print(f"val images: {len(files)}")

preds = {}
kappa = {}
for name, path in MODELS.items():
    m = YOLO(path)
    yp = []
    for r in m.predict(source=files, device="cpu", verbose=False, batch=64, stream=True):
        yp.append(CLASSES.index(r.names[r.probs.top1].lower()))
    yp = np.array(yp)
    preds[name] = yp
    kappa[name] = cohen_kappa_score(y_true, yp)
    print(f"{name:18s} acc={accuracy_score(y_true, yp)*100:.2f}%  cohen_kappa(model vs GT)={kappa[name]:.4f}")

np.savez(os.path.join(OUT, "paired_val_predictions.npz"),
         files=np.array(files), y_true=y_true, **preds)

def mcnemar(a, b):
    correct_a = (preds[a] == y_true); correct_b = (preds[b] == y_true)
    b_only = int(np.sum(correct_a & ~correct_b))   # a right, b wrong
    c_only = int(np.sum(~correct_a & correct_b))   # a wrong, b right
    n = b_only + c_only
    if n == 0:
        return {"pair": f"{a} vs {b}", "b": b_only, "c": c_only, "chi2": None, "p_value": 1.0, "note": "no discordant pairs"}
    chi2_stat = (abs(b_only - c_only) - 1) ** 2 / n      # with continuity correction
    p_chi = float(chi2.sf(chi2_stat, df=1))
    p_exact = float(binomtest(min(b_only, c_only), n, 0.5).pvalue)
    return {"pair": f"{a} vs {b}", "discordant_b_a_right": b_only, "discordant_c_b_right": c_only,
            "chi2_cc": round(chi2_stat, 4), "p_value_chi2": p_chi, "p_value_exact": p_exact,
            "significant_0.05": p_exact < 0.05}

pairs = [("proposed_aug_hho", "baseline_noaug"),
         ("proposed_aug_hho", "aug_no_hho"),
         ("proposed_aug_hho", "yolo11_aug_hho"),
         ("occlusion", "proposed_aug_hho")]
results = {"n_val": len(files), "cohen_kappa_model_vs_gt": {k: round(v, 4) for k, v in kappa.items()},
           "mcnemar": [mcnemar(a, b) for a, b in pairs]}
json.dump(results, open(os.path.join(OUT, "mcnemar_kappa.json"), "w"), indent=2)
print("\n=== McNemar's (2,004 paired val predictions) ===")
for r in results["mcnemar"]:
    print(f"{r['pair']:40s} b={r.get('discordant_b_a_right')} c={r.get('discordant_c_b_right')} "
          f"chi2={r.get('chi2_cc')} p_exact={r.get('p_value_exact'):.4f} sig={r.get('significant_0.05')}")
print(f"\nsaved -> {OUT}/mcnemar_kappa.json + paired_val_predictions.npz")
