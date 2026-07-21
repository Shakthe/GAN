# Task 2 — Calibration + uncertainty rejection: results

Model: final Task 1 model `hho_occlusion_run/weights/best.pt`.
Method: temperature scaling (Guo et al. 2017). No leakage — the 2,004 val images
were stratified-split (seed=42) into calibration (1,002, fits T) and held-out test
(1,002, all numbers below). Temp scaling done as softmax(log(p)/T). Traceable to
calibration.json, threshold_sweep.json, val_probs.npz, reliability_diagram.jpg.

## Calibration
- Fitted temperature T = 1.3217 (T>1 => was over-confident)
- ECE:  0.0210 -> 0.0098  (held-out test)
- NLL:  0.1365 -> 0.1254
- Accuracy: 95.81% (unchanged by temp scaling)

## Uncertainty band (chosen threshold tau = 0.80 on calibrated confidence)
- "Uncertain" (abstain): 5.1% of test predictions
- Accuracy on the 94.9% confident predictions: 97.37%  (vs 95.81% unfiltered)
- Full sweep 0.60-0.95 in threshold_sweep.json

## Notes
- Clean positive result, no caveats: calibration improved and selective prediction
  raises confident-set accuracy.
- The 95.81% here is on the held-out HALF of val (n=1,002); the full-val accuracy of
  the occlusion model is 96.21% (Task 1). Different n, both reported honestly.
