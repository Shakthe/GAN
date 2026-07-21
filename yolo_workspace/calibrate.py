"""
Task 2 — Confidence calibration (temperature scaling) + ECE, on the FINAL Task 1
model (hho_occlusion_run). Ref: Guo et al. 2017, "On Calibration of Modern NNs".

Setup (honest, no leakage): the current split has train+val only. We stratified-
split the 2,004 val images into:
  - calibration half  -> fit temperature T (minimize NLL)
  - held-out test half -> report ECE before/after, and the uncertainty-band sweep

Temperature scaling on softmax probs: softmax(z/T) == softmax(log(p)/T), so we
calibrate correctly from the exposed probabilities (the missing additive const
cancels inside softmax).

Phase 1 caches predictions to task2_results/val_probs.npz so later steps don't
re-run inference. Delete that file to force a fresh dump.
"""
import os
import json
import numpy as np
from scipy.optimize import minimize_scalar

MODEL = "../runs/classify/student_attention/hho_occlusion_run/weights/best.pt"
VAL = "yolo_dataset/val"
CLASSES = ["distracted", "focused"]   # YOLO alphabetical: distracted=0, focused=1
VALID = (".jpg", ".jpeg", ".png")
OUTDIR = "task2_results"
CACHE = os.path.join(OUTDIR, "val_probs.npz")
SEED = 42
CAL_FRAC = 0.5
EPS = 1e-12

os.makedirs(OUTDIR, exist_ok=True)


def dump_probs():
    from ultralytics import YOLO
    model = YOLO(MODEL)
    probs, labels, files = [], [], []
    for idx, cls in enumerate(CLASSES):
        cdir = os.path.join(VAL, cls)
        imgs = [os.path.join(cdir, f) for f in sorted(os.listdir(cdir)) if f.lower().endswith(VALID)]
        for r in model.predict(source=imgs, device="cpu", verbose=False, batch=64, stream=True):
            p = r.probs.data.cpu().numpy().astype(np.float64)  # [p_distracted, p_focused]
            probs.append(p); labels.append(idx)
        files.extend(imgs)
    np.savez(CACHE, probs=np.array(probs), labels=np.array(labels), files=np.array(files))
    print(f"cached {len(labels)} predictions -> {CACHE}")


def softmax_rows(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def temp_scale(probs, T):
    """Temperature-scaled probs: softmax(log(p)/T)."""
    return softmax_rows(np.log(probs + EPS) / T)


def nll(T, probs, labels):
    p = temp_scale(probs, T)
    return -np.mean(np.log(p[np.arange(len(labels)), labels] + EPS))


def ece(probs, labels, n_bins=15):
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == labels).astype(np.float64)
    bins = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    N = len(labels)
    for i in range(n_bins):
        m = (conf > bins[i]) & (conf <= bins[i + 1])
        if m.sum() == 0:
            continue
        e += (m.sum() / N) * abs(correct[m].mean() - conf[m].mean())
    return e


def stratified_split(labels, frac, seed):
    rng = np.random.default_rng(seed)
    cal, test = [], []
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        rng.shuffle(idx)
        k = int(round(len(idx) * frac))
        cal.extend(idx[:k]); test.extend(idx[k:])
    return np.array(sorted(cal)), np.array(sorted(test))


if __name__ == "__main__":
    if not os.path.exists(CACHE):
        dump_probs()
    d = np.load(CACHE, allow_pickle=True)
    probs, labels = d["probs"], d["labels"]
    print(f"loaded {len(labels)} val predictions ({(labels==0).sum()} distracted, {(labels==1).sum()} focused)")

    cal_idx, test_idx = stratified_split(labels, CAL_FRAC, SEED)
    pc, lc = probs[cal_idx], labels[cal_idx]
    pt, lt = probs[test_idx], labels[test_idx]
    print(f"calibration: {len(cal_idx)}   held-out test: {len(test_idx)}")

    res = minimize_scalar(nll, bounds=(0.3, 6.0), args=(pc, lc), method="bounded")
    T = float(res.x)

    ece_before = ece(pt, lt)
    ece_after = ece(temp_scale(pt, T), lt)
    nll_before = nll(1.0, pt, lt)
    nll_after = nll(T, pt, lt)
    acc = (pt.argmax(1) == lt).mean()  # unchanged by temp scaling

    out = {
        "model": MODEL, "seed": SEED, "cal_frac": CAL_FRAC,
        "n_cal": int(len(cal_idx)), "n_test": int(len(test_idx)),
        "temperature": T,
        "test_accuracy": float(acc),
        "ece_before": float(ece_before), "ece_after": float(ece_after),
        "nll_before": float(nll_before), "nll_after": float(nll_after),
    }
    with open(os.path.join(OUTDIR, "calibration.json"), "w") as fh:
        json.dump(out, fh, indent=2)

    print("\n===== TEMPERATURE SCALING (held-out test) =====")
    print(f"fitted T           : {T:.4f}   (T>1 => model was over-confident)")
    print(f"test accuracy      : {acc*100:.2f}%  (temp scaling does NOT change accuracy)")
    print(f"ECE  before / after: {ece_before:.4f} / {ece_after:.4f}")
    print(f"NLL  before / after: {nll_before:.4f} / {nll_after:.4f}")
    print(f"saved -> {OUTDIR}/calibration.json")

    # threshold sweep on CALIBRATED confidence (held-out test)
    ptc = temp_scale(pt, T)
    conf = ptc.max(1)
    pred = ptc.argmax(1)
    print("\n===== UNCERTAINTY BAND SWEEP (calibrated conf, held-out test) =====")
    print(f"{'thr':>5} {'%Uncertain':>11} {'n_conf':>7} {'conf_acc':>9} {'full_acc':>9}")
    sweep = []
    for thr in [0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]:
        keep = conf >= thr
        pct_unc = 100 * (~keep).mean()
        conf_acc = (pred[keep] == lt[keep]).mean() * 100 if keep.sum() else float("nan")
        sweep.append({"thr": thr, "pct_uncertain": pct_unc,
                       "n_confident": int(keep.sum()), "confident_acc": conf_acc})
        print(f"{thr:>5.2f} {pct_unc:>10.1f}% {keep.sum():>7d} {conf_acc:>8.2f}% {acc*100:>8.2f}%")
    with open(os.path.join(OUTDIR, "threshold_sweep.json"), "w") as fh:
        json.dump(sweep, fh, indent=2)
    print(f"saved -> {OUTDIR}/threshold_sweep.json")
