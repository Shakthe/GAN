# CVIP 2026 Resubmission — Engineering Work Handoff Report

**Paper:** *"Beyond Continuous Video: Ultra-Lightweight Attention Tracking via Sparse Sampling and an HHO-Optimized YOLOv8"*
**Status:** Round-1 REJECTED → Round-2 revision in progress.
**This document:** a complete, precise record of all experimental work done in this engineering session, prepared for the agent that will write/revise the paper in Overleaf.
**Date of work:** 2026-07-18 to 2026-07-20.
**Companion figures:** all research-relevant images are in the sibling folder **`research_image_bundle/`** (indexed by `research_image_bundle/00_INDEX.md`). Inline `[FIGURE → ...]` markers below point to specific files. See §13 for the full figure map and honesty flags.

---

## 0. READ THIS FIRST — RULES FOR THE PAPER-WRITING AGENT

This project operates under a strict integrity rule from the human author: **every number in the paper must be real, verified, and traceable to an experiment that was actually run. Never fabricate, round favorably, estimate, or "reasonably guess" a metric.** The work below honors that. You must too.

**Hard constraints when writing:**
1. **Only use numbers that appear in this report or in the cited JSON/CSV artifacts.** Do not invent precision, confidence intervals, p-values, or extra decimal places that are not here.
2. **Several numbers in the CURRENT paper draft (Table 1) are NOT reproducible and are contradicted by real runs** (see §3.4 and §8). Do not re-use the old Table 1 values. Use the regenerated/verified values, or mark rows as "to be regenerated."
3. **Respect the "honest findings."** Two of the three completed analyses have caveats or null results (Task 1 real-world subset is a NULL result; Task 3 and Task 4 are incomplete). Do NOT write these up as successes. The exact defensible claims are spelled out per task.
4. **The dataset is NOT proprietary and the split is NOT subject-independent** in the current work — the paper's existing wording on both is inaccurate (see §3). Do not repeat those claims.
5. When a required number does not yet exist (e.g., DAiSEE results), write a clearly-marked placeholder like `[PENDING: DAiSEE zero-shot — not yet run]`, never a plausible fill-in.
6. Cite Guo et al. 2017 ("On Calibration of Modern Neural Networks") for temperature scaling. Cite DAiSEE's originating paper if/when DAiSEE results are added.

---

## 1. PROJECT & REVIEWER CONTEXT

**System under study:** A binary image classifier — **Focused vs Distracted** — built on **YOLOv8n-cls** (nano classification model), trained on a student-attention image dataset, hyperparameter-tuned with **Harris Hawks Optimization (HHO)**. The deployment concept is **sparse sampling**: capture 1 frame every 10 seconds instead of processing continuous video (the paper's efficiency angle).

**Round-1 reviewer feedback (condensed), which this work targets:**
- **Reviewer 1:** insufficient dataset/split/hardware detail; unfair cross-dataset comparisons in the literature table.
- **Reviewer 2:** no real architectural/algorithmic novelty — the paper only integrates existing techniques (YOLOv8, HHO, augmentation, Grad-CAM).
- **Reviewer 3:** proprietary dataset hurts reproducibility; robustness across lighting/environment/hardware unclear; binary Focused/Distracted framing may oversimplify attention.

**Four planned tasks (this session addressed 1 & 2 fully, 3 partially, 4 not started):**
1. Occlusion-aware augmentation (novelty + robustness) — **DONE**.
2. Confidence calibration + uncertainty rejection (technical depth + robustness) — **DONE**.
3. Public benchmark comparison on DAiSEE (fair comparison + reproducibility) — **DONE** (zero-shot + fine-tune; fine-tune is a degenerate majority-class collapse — see §6).
4. Subject-independent split via participant grouping + retrain (methodological rigor) — **DONE** via face-clustering; **the key finding: accuracy 96%→79% under a subject-independent split** (see §7).

---

## 2. COMPUTE ENVIRONMENT & REPRODUCIBILITY

| Item | Value |
|---|---|
| Machine | MacBook Air **M4**, 10 CPU cores, 16 GB unified memory |
| Accelerator | **Apple MPS** (Metal). `torch.backends.mps.is_available() == True`. **No CUDA / no NVIDIA GPU.** `torch.cuda.is_available() == False` |
| PyTorch | 2.8.0 |
| OpenCV | 4.13.0 |
| Python | 3.9.6, venv at `./venv/` |
| Framework | Ultralytics YOLO (YOLOv8n-cls, YOLO11n-cls) |
| Training device | `mps` for all `.train()` calls |
| Eval/inference device | `cpu` (deterministic, avoids MPS quirks) for metrics, Grad-CAM, face detection |

**Hardware history (for the Methods "hardware" detail Reviewer 1 wanted):** experiments were originally started on a Dell PC, then moved to the M4 Mac. The training-run timestamps and `device="mps"` in the saved runs confirm **the reported results were produced on the M4 via MPS.**

**Observed timing (M4/MPS, imgsz=128, batch=64):**
- ~52 s/epoch on the full ~8k-image training set. A 15-epoch training ≈ 13 min.
- One HHO trial (3 epochs) ≈ 156 s. A full HHO search (6 trials) ≈ 16 min.
- A complete "HHO + 15-epoch final train" cycle ≈ 30–40 min.
- The occlusion final model: 704 s for 15 epochs.

**Code device-agnosticism:** there are **no hardcoded `.cuda()` calls anywhere**; all scripts use `device="mps"` or auto-detect. No device rewrite was needed.

**Determinism:** all NEW runs created this session are **seeded (seed=42)**. The ORIGINAL baseline runs were **unseeded**, so exact bit-reproduction of the old numbers is not possible; however the saved `hho_optimized_run` checkpoint reproduces its logged 96.21% top-1 exactly when re-evaluated.

---

## 3. DATASET — GROUND TRUTH (what is actually on disk) AND CORRECTIONS TO THE PAPER

This section is critical. The current paper draft makes several claims that **do not match the data on disk.** Use the corrected facts below.

### 3.1 What the classifier was actually trained/evaluated on
The single split used for **all** YOLO training/eval in the project is `yolo_workspace/yolo_dataset/`, an image-level random 80/20 split:

| Split | focused | distracted | total |
|---|---|---|---|
| train | 5,105 | 2,910 | **8,015** |
| val   | 1,288 | 716   | **2,004** |
| **total** | 6,393 | 3,626 | **10,019** |

- The **val set (2,004 images) is what the paper calls the "test set."** There is **no third held-out test split**; train + val only.
- The split is **random at the image level** (`prepare_data.py`), i.e. augmented copies of the same base image and the same participant can appear in BOTH train and val. **It is NOT subject-independent.** (This is exactly Reviewer 1's methodology concern; Task 4 was meant to fix it.)

### 3.2 Image inventory on disk
- `images/`: **9,120** files = **2,120** `img_000900+` (Kaggle-merged) + **7,000** `aug_######` (classical augmentation).
- The **original manually-labelled base images `img_000001`–`img_000899` (~899) are NOT in `images/`** anymore. They survive only *inside* `yolo_dataset/` (they were copied there before being removed from `images/`).
- `final_classification.csv`: **10,019** label rows (6,393 focused / 3,626 distracted). It references ~899 images no longer in `images/`; `prepare_data.py` silently skips missing files via an `os.path.exists` guard.

### 3.3 The base dataset is PUBLIC, not proprietary
- `labeled_kaggle_dataset/` is the **public Kaggle dataset `programmer3/student-concentration-image-dataset`** ("Student-engagement-dataset").
- It is organized by **emotion/engagement category**, NOT by participant:
  `Engaged/{Focused, Confused, Frustrated}` and `Not Engaged/{Bored, Drowsy, Looking Away}` (2,120 images on disk).
- The merge step (`merge_dataset.py`) auto-labelled **"Not Engaged" → distracted**, **"Engaged" → focused**.
- **The paper's "proprietary dataset" claim is inaccurate for the base data.** The "3,019 base images" = ~899 original manual captures + 2,120 public Kaggle images. **Do not describe the base data as proprietary.** (This directly affects the Reviewer 3 reproducibility response.)

### 3.4 Table 1 in the current paper is NOT reproducible
- The training runs only ever logged **`accuracy_top1` / `accuracy_top5`** — **no Precision/Recall/F1 was ever saved by any training run.** All P/R/F1 in the current Table 1 have no traceable source.
- There is **no saved run** corresponding to the paper's **"No Aug, No HHO" (84.1%)** row or its **"Aug, No HHO" (94.1%)** row.
- The runs that DO exist:
  - `baseline_run` — YOLOv8n-cls, trained on the FULL augmented dataset with default hyperparameters (this IS an "Aug, No HHO" configuration). Logged top-1 = **96.16%**, NOT 94.1%.
  - `hho_optimized_run` — YOLOv8n-cls + Aug + HHO ("proposed"). Logged top-1 = **96.21%** (matches the paper's ~96.2%). ✔ verified below.
  - `yolo11_optimized_run` — YOLO11n-cls + Aug + HHO. Logged top-1 = **95.91%** (matches the paper's ~95.9%).
- **Conclusion (now RESOLVED — see §8.1):** Table 1 was fully regenerated. Verified: No-Aug 95.31% (not 84.1%), Aug 96.16% (not 94.1%), Aug+HHO 96.21% (≈matches), YOLO11 95.91% (≈matches). The old baseline accuracies were substantially wrong and the augmentation/HHO gains are marginal. Use §8.1's table.

### 3.5 HHO is within-noise on this data (be careful with claims)
- Baseline (aug, no HHO) top-1 **96.16%** vs HHO-optimized **96.21%** = **+0.05 pts** (≈ 1 image on the 2,004-image val set).
- The HHO search itself is deliberately tiny: **population = 3, iterations = 2, 3 epochs per trial** (a comment in `hho_optimizer.py` explicitly says this is "low ... satisfies the 'used HHO' requirement for the paper"). HHO tunes only learning rate and momentum.
- Original HHO best params: **lr = 0.003317, momentum = 0.954203**.
- **Do not claim HHO produces a meaningful accuracy gain.** The honest framing is that HHO was applied for principled hyperparameter selection; the accuracy difference vs baseline is within run-to-run noise.

### 3.6 All models already use generic RandomErasing
Ultralytics classification training applies **`erasing=0.4`** (RandomErasing) by DEFAULT. This was active in **every** run, including the baseline. So any occlusion-augmentation claim must be framed as **"targeted lower-face occlusion ON TOP OF the default generic RandomErasing"**, i.e. targeted-vs-generic, never "occlusion vs no occlusion at all."

---

## 4. TASK 1 — OCCLUSION-AWARE AUGMENTATION (COMPLETE)

**Reviewer targets:** R2 (novelty), R3 (robustness).

### 4.1 Motivation
The paper's Fig. 6 failure analysis showed the primary failure mode is misclassifying a genuinely **distracted** student as **focused** when a hand resting on the chin/cheek occludes the lower-face landmarks. Task 1 turns this into a formal, citable augmentation step: synthetically introduce hand-to-face-style lower-face occlusion during training to build robustness to it.
`[FIGURE → 01_motivation_and_existing_figures/fig6_failure_cases_MOTIVATES_task1.jpg]` — the motivating failure cases (⚠ only 2 anecdotes; see §4.6C).

### 4.2 Method (as implemented) — `augmentation_workspace/occlusion_aug.py`, function `apply_hand_occlusion()`
Face-aware occlusion, placed relative to the DETECTED FACE (not the image frame, because these are wide webcam shots where the face is a small part of the frame):
- **Face localization:** OpenCV **DNN res10 SSD** detector (`models/res10_300x300_ssd_iter_140000.caffemodel` + `deploy.prototxt`, fetched from OpenCV's official repos), confidence ≥ 0.5, largest face taken. **Fallback:** Haar cascades (frontal → profile). **If no face is found by either → occlusion is SKIPPED** (image left clean), so every materialized occlusion is a genuine face occlusion. (An earlier Haar-only version with a blind "upper-center" fallback was rejected because ~10% of patches landed on torso/forehead; the DNN detector fixed this.)
- **Patch geometry (relative to face box `fw × fh`):** width = U(0.55, 0.95)·fw; height = U(0.45, 0.70)·fh; top anchored at `fy + 0.45·fh` (lower face); horizontal center = face-center ± U(−0.15, +0.15)·fw (cheek/chin jitter).
- **Fill:** solid neutral gray value U(100, 150) across all 3 channels + light Gaussian texture (σ=5). Deliberately NOT skin-coloured (to avoid biasing toward a skin tone) — it teaches "this region may be uninformative", not "this is a hand."
- **Application probability:** 0.5 per training image (selected), materialized offline; reproducible via seeded numpy Generator.
- The existing affine/color-jitter/Gaussian-noise augmentation pipeline (`augment.py`) was **NOT modified**; occlusion is a new, separate module.

`[FIGURE → 02_task1_occlusion/A_occlusion_augmentation_preview.jpg]` — 8 original→occluded examples (Methods figure for the new augmentation).

**What this augmentation IS (for honest Methods text):** targeted, face-localized occlusion regularization in the Cutout / Random-Erasing family, aimed specifically at the lower-face region identified by the failure analysis. Its novelty is the **face-aware targeting driven by the documented failure mode**, not a new mechanism. It does NOT detect hands, does NOT recognize a hand at inference, and only confers robustness to LOWER-FACE occlusion (a hand over the eyes/forehead remains out-of-distribution).

### 4.3 Occlusion-augmented dataset — `yolo_dataset_occ/` (built by `build_occlusion_dataset.py`, seed=42)
- `val/` copied **unchanged** (never occluded) so accuracy stays comparable to baseline.
- `train/`: same 8,015 image identities, same count. Of these, 4,034 were selected (p=0.5); occlusion was **applied to 3,948 (97.9% of selected)** — **3,927 via DNN, 21 via Haar** — and **86 skipped (no face)**. **Effective occlusion share = 49.3% of the train set.**
- Manifest of per-image decisions: `augmentation_workspace/occlusion_train_manifest.csv`.

### 4.4 Occlusion model training — `train_occlusion.py` → run `hho_occlusion_run`
- Re-ran the SAME HHO process (Pop=3, Iter=2, bounds identical, 3 epochs/trial, AdamW, imgsz=128, batch=64, MPS), **seeded**, on `yolo_dataset_occ`.
- HHO trial accuracies: 0.9466, 0.9561, 0.9351, 0.9521, 0.9561, 0.9531. **Best = 0.9561.**
- **HHO best params (occlusion): lr = 0.0028228, momentum = 0.8424100** (`best_hho_params_occ.txt`).
- Final model: 15 epochs → `runs/classify/student_attention/hho_occlusion_run/weights/best.pt`. Logged internal top-1 = 0.96008.
- HHO trial runs saved as `hho_occ_test_1` … `hho_occ_test_6`. Nothing overwritten.

### 4.5 Metrics tool — `yolo_workspace/eval_metrics.py`
All Task-1/2/3 metrics use this one scikit-learn evaluator (Accuracy, per-class + macro + weighted Precision/Recall/F1, confusion matrix), run on `device=cpu`. YOLO class order is alphabetical: **distracted = 0, focused = 1.** Every eval writes a JSON to `task1_results/` (or `task2_results/`, `daisee_results/`).

### 4.6 RESULTS — all verified, traceable to JSONs in `yolo_workspace/task1_results/`

**(A) Ablation on the clean val set (2,004 images):**
| Config | Accuracy | Weighted P | Weighted R | Weighted F1 | Confusion [[TN_d,FP],[FN,TP_f]] | JSON |
|---|---|---|---|---|---|---|
| Before: YOLOv8 + Aug + HHO | **96.21%** | 96.20% | 96.21% | 0.9620 | [[675,41],[35,1253]] | `metrics_before_aug_hho.json` |
| After: + lower-face occlusion | **96.21%** | 96.20% | 96.21% | 0.9620 | [[673,43],[33,1255]] | `metrics_after_occ_cleanval.json` |

Per-class (before): distracted P=95.07 R=94.27 F1=0.9467 (n=716); focused P=96.83 R=97.28 F1=0.9706 (n=1288).
Per-class (after): distracted P=95.33 R=93.99 F1=0.9466 (n=716); focused P=96.69 R=97.44 F1=0.9706 (n=1288).
**Clean accuracy is IDENTICAL (a tie), not an improvement.** Honest claim: occlusion augmentation costs nothing on clean data.

**(B) Synthetic lower-face occlusion robustness (1,966 face-localized val images; built by `build_val_occlusion.py`, seed=123):**
Same image identities evaluated clean vs synthetically occluded.
| Model | Clean acc (same imgs) | Occluded acc | Degradation |
|---|---|---|---|
| Before (aug+HHO) | 96.29% | 94.20% | **−2.09 pts** |
| After (+occlusion) | 96.24% | 96.13% | **−0.11 pts** |

- **Robustness gain on occluded images: +1.93 pts** (94.20% → 96.13%).
- Mechanistic detail: under synthetic occlusion the BEFORE model's *focused* recall collapses (70 focused images misread as distracted; focused R 97.43→94.55), while distracted recall is unchanged (44 misses both). The occlusion model keeps focused recall high (32 misses; R 97.51). JSONs: `metrics_{before,after}_on_synthocc.json`, `_synthocc_clean.json`.
- **CAVEAT (must state in paper):** this tests robustness to OUR OWN gray-patch occluder — the same perturbation family the model was trained on. It is partly circular. It is legitimate as a robustness demonstration but is NOT evidence of real-world benefit.

**(C) Real hand-to-face test subset (manually confirmed) — THE HONEST NULL RESULT:**
Candidate pool = top-60 distracted val images ranked by a hand-near-face skin-fraction heuristic (`find_occlusion_candidates.py`). I (the engineering agent) visually reviewed all 60 at full resolution and labelled them (recorded in `augmentation_workspace/occlusion_real_labels.csv`; per-image predictions in `task1_results/real_subset_review/predictions.csv`; annotated sheets in `task1_results/real_subset_review/review_tierA.jpg` and `review_tierB.jpg`). Criterion: hand/fingers occluding the lower-mid face.
`[FIGURE → 02_task1_occlusion/B_real_handface_candidates_top60.jpg]` — candidate pool. `[FIGURE → 02_task1_occlusion/C_real_subset_tierA_annotated_predictions.jpg]` and `[FIGURE → .../D_real_subset_tierB_annotated_predictions.jpg]` — the confirmed subsets with per-image before/after predictions (⚠ NULL result — both models identical; use as robustness/limitation figure, not a success). All candidates are distracted ground truth, so accuracy = % correctly called distracted (the exact Fig-6 failure direction).

| Subset | n | Before acc | After acc | Δ |
|---|---|---|---|---|
| Tier A (clean hand-on-face, no phone) | 12 | 91.67% (11/12) | 91.67% (11/12) | **0.0** |
| Tier B (hand at lower face + phone present) | 8 | 100% (8/8) | 100% (8/8) | **0.0** |

- **NO measurable improvement on real hand-to-face images.** Both models are per-image identical (same single Tier-A miss, image `aug_005022.jpg`; on that image the occlusion model is actually *more confidently wrong*: focused 86% vs 60%).
- The baseline already handles these real cases well, so there was little to fix; n is tiny (one image = 8.3%), giving almost no statistical resolution.
- **The Fig-6 "failure" was 2 cherry-picked anecdotes**; on a proper (if small) real set the baseline is not substantially failing.

### 4.7 What can and CANNOT be claimed for Task 1 (use verbatim in framing)
- **DEFENSIBLE:** "A targeted lower-face occlusion augmentation, motivated by our failure analysis, improves robustness to synthetic lower-face occlusion (+1.93 pts on occluded images; degradation cut from −2.09 to −0.11 pts) at ZERO cost to clean-set accuracy (96.21% → 96.21%)."
- **NOT DEFENSIBLE:** any claim that it fixes the real-world hand-on-face failure, or that it improves headline accuracy. Real-subset evidence is a null.
- **Recommended paper framing:** present Task 1 as a **robustness analysis / regularization study**, not an accuracy-improving method. Explicitly note the generic-RandomErasing baseline (§3.6) and the circularity of the synthetic test.

---

## 5. TASK 2 — CONFIDENCE CALIBRATION + UNCERTAINTY REJECTION (COMPLETE — CLEAN POSITIVE RESULT)

**Reviewer targets:** R2 (technical depth), R3 (robustness). **Method:** temperature scaling (cite **Guo et al., 2017**). Script: `yolo_workspace/calibrate.py`; diagram: `make_reliability_diagram.py`.

### 5.1 Setup (no leakage)
- Model calibrated = the **final Task-1 occlusion model** (`hho_occlusion_run/weights/best.pt`).
- Because the split has no separate test set, the 2,004 val images were **stratified-split (seed=42) into a calibration half (1,002, used to fit T) and a held-out test half (1,002, used for ALL reported ECE/uncertainty numbers).** This avoids fitting and evaluating on the same data.
- Temperature scaling implemented on softmax probabilities as `softmax(log(p)/T)` (mathematically identical to `softmax(z/T)` on logits; the missing additive constant cancels inside softmax). Predictions cached in `task2_results/val_probs.npz`.

### 5.2 Calibration results (held-out test half, n=1,002) — `task2_results/calibration.json`
| Metric | Before (T=1) | After (T=1.3217) |
|---|---|---|
| ECE (15-bin) | **0.0210** | **0.0098** |
| NLL | 0.1365 | 0.1254 |
| Accuracy | 95.81% | 95.81% (unchanged — temperature scaling never changes argmax) |

- **Fitted temperature T = 1.3217** (> 1 ⇒ the model was mildly over-confident).
- **ECE more than halved (0.0210 → 0.0098).** Reliability diagram: `task2_results/reliability_diagram.jpg` (before/after panels with over-confidence gap shaded; high-confidence bins tighten to the diagonal after scaling).
`[FIGURE → 03_task2_calibration/reliability_diagram_before_after.jpg]` — the calibration figure (fully verified, safe to use as-is).

### 5.3 Uncertainty ("Uncertain") rejection band — `task2_results/threshold_sweep.json`
Threshold on **calibrated** confidence; below τ → output "Uncertain" (abstain). Sweep on held-out test (n=1,002; full-set accuracy 95.81%):
| τ | % Uncertain | n confident | Confident-only accuracy |
|---|---|---|---|
| 0.60 | 1.4% | 988 | 96.66% |
| 0.65 | 2.0% | 982 | 96.84% |
| 0.70 | 3.2% | 970 | 97.22% |
| 0.75 | 4.3% | 959 | 97.29% |
| **0.80 (CHOSEN)** | **5.1%** | **951** | **97.37%** |
| 0.85 | 6.7% | 935 | 97.75% |
| 0.90 | 9.8% | 904 | 98.01% |
| 0.95 | 17.7% | 825 | 98.67% |

- **Chosen operating point τ = 0.80** (approved by the human). Rationale: after calibration confidence ≈ accuracy, so τ=0.80 ≈ "only decide when calibrated reliability ≥ 80%"; it is the knee of the trade-off — rejecting only 5.1% cuts error from 4.19% to 2.63% (~37% relative error reduction), whereas τ≥0.90 costs disproportionately more coverage for diminishing accuracy.
- **Task-2 headline result:** at τ=0.80, **5.1% of predictions are deferred as "Uncertain"; on the remaining 94.9% confident predictions accuracy rises to 97.37% (vs 95.81% unfiltered).**

### 5.4 What can be claimed for Task 2
- **DEFENSIBLE, no caveats:** "Temperature scaling reduces ECE from 0.0210 to 0.0098 (halved) with no accuracy change; a calibrated-confidence rejection band at τ=0.80 defers 5.1% of frames as Uncertain and raises accuracy on the retained predictions to 97.37% from 95.81%." This is the cleanest positive result of the session.
- Note the 95.81% here is on the held-out HALF of val (n=1,002); the occlusion model's full-val accuracy is 96.21% (§4.6A). Both are honest; just keep the n straight.

---

## 6. TASK 3 — PUBLIC BENCHMARK (DAiSEE) — COMPLETE (zero-shot + fine-tune)

**Reviewer targets:** R1 (fair comparison), R3 (reproducibility).

- **Approved dataset:** **DAiSEE** (standard academic student-engagement benchmark; ~9k 10-s webcam clips, 112 subjects, engagement/boredom/confusion/frustration each 0–3). Research-use with citation; access-gated download.
- **Approved binary mapping:** Engagement level **{0,1} → distracted**, **{2,3} → focused**.
- **Alignment bonus for the paper:** DAiSEE clips are 10 s and the method is "1 frame / 10 s", so extraction takes **one middle frame per clip** — this mirrors the paper's sparse-sampling exactly. Good sentence for the Methods.
- **STATUS: COMPLETE.** DAiSEE was downloaded (`~/Downloads/DAiSEE`, standard layout). Frames extracted (1 middle frame per 10-s clip = the paper's sparse sampling). Both zero-shot and a light fine-tune were run. Full details + honesty flags in `daisee_workspace/daisee_results/SUMMARY.md`; JSONs `metrics_daisee_zeroshot.json`, `metrics_daisee_finetuned.json`.
- Pipeline (`daisee_workspace/`): `extract_daisee_frames.py`, `run_daisee_eval.py`, `train_daisee_finetune.py`, `README.md`.

### 6.1 DAiSEE class balance (SEVERE — read before interpreting)
Test: **1,696 focused / 88 distracted (95.1% focused)**. Train: 5,111 / 247. Val: 1,263 / 166.
Because Test is ~95% focused, **accuracy is a poor summary** (an always-"focused" predictor scores ~95%). **Macro-F1 and per-class recall are the honest metrics.**

### 6.2 Results on DAiSEE Test (n=1,784)
| Config | Accuracy | Macro-F1 | distracted P/R/F1 (n=88) | focused P/R/F1 (n=1,696) | Confusion |
|---|---|---|---|---|---|
| **Zero-shot** (no fine-tune) | 68.05% | **0.468** | 7.57 / **48.86** / 0.131 | 96.30 / 69.04 / 0.804 | [[43,45],[525,1171]] |
| Fine-tuned (10 ep, lr 1e-3) | 95.24% | 0.531 | 80.00 / **4.55** / 0.086 | 95.29 / 99.94 / 0.976 | [[4,84],[1,1695]] |

(Own-dataset clean-val accuracy of this model for reference: 96.21%.)

### 6.3 HONEST interpretation — REQUIRED framing
- **Zero-shot (the reportable cross-dataset number):** large, expected drop (96%→68% acc; macro-F1 0.47). Two causes: (a) 95/5 imbalance; (b) genuine **label-semantic shift** — our model flags 525 of 1,696 DAiSEE "focused" clips as distracted because DAiSEE labels many heads-down/looking-away frames as *engaged* whereas our data calls them *distracted*. This is the honest generalization gap answering Reviewers 1 & 3.
- **Fine-tuned = DEGENERATE. DO NOT report the 95.24% as an improvement.** The model collapsed to the majority class (predicts "focused" for 1,779/1,784). Accuracy rose only because Test is 95% focused; **distracted recall CRASHED from 48.9% → 4.55%** and macro-F1 barely moved (0.468→0.531). Naive fine-tuning on DAiSEE's imbalance made the class that matters WORSE. A class-balanced fine-tune (resampling / class weights / focal loss) would be needed for a meaningful adapted number — NOT done.

---

## 7. TASK 4 — SUBJECT-INDEPENDENT SPLIT (via face-clustering) — COMPLETE. THE KEY FINDING.

**Reviewer targets:** R1 (split rigor), R3 (generalization). Full details + caveats in `yolo_workspace/task4_results/SUMMARY.md`.

### 7.1 Method
No participant folders exist (§3.3), so participants were **recovered by face clustering**: YuNet detection + **SFace** aligned embeddings → agglomerative clustering (cosine dist 0.45). Whole clusters (people) were assigned to **disjoint** train/test pools with a leakage guard; the train pool was re-augmented (classical + Task-1 occlusion) and the test pool kept RAW; then YOLOv8n + HHO retrained. Model: `hho_subject_indep_run` (HHO lr=0.001169, mom=0.81122). Scripts: `augmentation_workspace/{cluster_participants,recluster,assign_pools,build_subject_dataset}.py`, `yolo_workspace/{train_subject,calibrate_subject,make_task4_figure}.py`.

### 7.2 Participant recovery (base = 3,019 `img_*`)
- Identifiable (face found): **2,612**; **unidentifiable (no face) — EXCLUDED: 407**. ~28 clusters.
- **One dominant subject ≈ 1,273 imgs (~49% of faces).**
- **Label–identity confound (important):** that one subject is **1,243 of 1,878 focused images = 66% of all "focused."** "Distracted" concentrates in a few other people. So the random split let the model exploit identity/background, not attention.

### 7.3 Subject-disjoint split
- TRAIN: 22 people, 2,319 base imgs (1,669 f / 650 d) → re-augmented to 6,957.
- TEST: 6 people, 293 base imgs (209 f / 84 d), RAW.
- Base ratio 88.8 / 11.2 (not 80/20: the dominant subject is forced into train).
- **Leakage audit:** max cross-pool centroid cos-sim = 0.45 (one borderline pair). Face clustering is approximate — SFace poorly separates some low-res webcam faces; residual leakage risk is non-zero and documented.

### 7.4 RESULTS (held-out subject-independent test, n=293, via `eval_metrics.py`)
| Split | Accuracy | Macro-F1 | Distracted P/R/F1 | Focused recall | Confusion |
|---|---|---|---|---|---|
| Random image-level (old) | 96.21% | 0.959 | 95.3 / 94.0 / 0.947 | 97.4% | [[673,43],[33,1255]] |
| **Subject-independent (new)** | **78.84%** | **0.648** | 95.8 / **27.4** / 0.426 | 99.5% | [[23,61],[1,208]] |

- **Accuracy 96.2% → 78.8%; macro-F1 0.959 → 0.648; distracted recall 94% → 27%.** The model collapses toward "focused" on unseen people (61 of 84 distracted misread).
- (Ultralytics' training-internal top-1 logged 67.9%; the 78.84% is via `eval_metrics.py`/`predict`, the SAME method as every other number here — apples-to-apples. Gap = inference preprocessing.)

### 7.5 Recalibration of the final combined model (Task 2 re-run; test n≈147 — NOISY)
- T=1.281; ECE 0.1124 → 0.1052 (barely; small n). Much worse-calibrated than the random-split model (0.010). `task4_results/calibration_subject.json`.
- Uncertainty band τ=0.80: **52.4% flagged "Uncertain"** (the model appropriately signals low confidence on unseen people), confident-subset accuracy 95.7%.

### 7.6 REQUIRED framing for the paper
**This is the session's most important result.** The 96% was optimistic: under a subject-independent split the same occlusion+HHO pipeline reaches **~79% accuracy / 0.65 macro-F1**, distracted recall collapsing to 27%. Report both, clearly labelled old-split vs new-split, as the honest answer to Reviewers 1 & 3. **Limitations to state explicitly:** approximate face-clustering (residual cross-pool sim 0.45), small imbalanced test (293), 407 unidentifiable images excluded, and the label–identity confound (one subject = 66% of "focused").

---

## 8. CONSOLIDATED, PAPER-READY RESULTS (verified only)

### 8.1 Main results — FULLY VERIFIED Table 1 (own dataset, clean val n=2,004, all via `eval_metrics.py`)
| Configuration | Accuracy | Weighted P | Weighted R | Weighted F1 | Paper's OLD claim | Source run + JSON |
|---|---|---|---|---|---|---|
| YOLOv8n, **No Aug, No HHO** | **95.31%** | 95.30% | 95.31% | 0.9530 | 84.1% | `baseline_noaug_run` / `metrics_table1_row1_noaug_nohho.json` |
| YOLOv8n, **Aug, No HHO** | **96.16%** | 96.15% | 96.16% | 0.9616 | 94.1% | `baseline_run` / `metrics_table1_row2_aug_nohho.json` |
| YOLOv8n, **Aug + HHO** (proposed) | **96.21%** | 96.20% | 96.21% | 0.9620 | 96.2% | `hho_optimized_run` / `metrics_before_aug_hho.json` |
| YOLO11n, **Aug + HHO** | **95.91%** | 95.91% | 95.91% | 0.9591 | 95.9% | `yolo11_optimized_run` / `metrics_table1_row4_yolo11_aug_hho.json` |
| YOLOv8n, **Aug + HHO + lower-face occlusion** (Task 1) | 96.21% | 96.20% | 96.21% | 0.9620 | (new) | `hho_occlusion_run` / `metrics_after_occ_cleanval.json` |

**⚠ CRITICAL — the paper's ablation narrative is contradicted by the verified numbers.** The paper claims augmentation gives ≈+10 pts (84.1→94.1) and HHO ≈+2 pts. In reality: the base model already reaches **95.31%**; offline augmentation adds only **~0.85 pts** (95.31→96.16) and HHO only **~0.05 pts** (96.16→96.21). **Augmentation and HHO are marginal, not dramatic, contributions.** Do NOT reuse the 84.1 / 94.1 numbers or the "+10% from augmentation" claim.

**Ablation definition (state in Methods):** all five rows retain Ultralytics' default *train-time* augmentation (flips, HSV, RandomErasing p=0.4); the ablated variable is the **offline `augment.py` pipeline** (the +7,000 `aug_` images) and HHO. "No Aug" = base `img_*` images only (2,403 train), not "no augmentation of any kind" — which is why it is already ~95%.

### 8.2 Robustness (Task 1)
Synthetic lower-face occlusion (n=1,966): Before 94.20% vs After 96.13% (+1.93); degradation −2.09 vs −0.11. Real hand-to-face: Tier A (n=12) 91.67% both; Tier B (n=8) 100% both (NULL improvement).

### 8.2b Cross-dataset (Task 3, DAiSEE Test n=1,784)
Zero-shot: **68.05% acc, macro-F1 0.468**, distracted recall 48.9%. Fine-tuned (10 ep): 95.24% acc but **degenerate** (distracted recall 4.55%, macro-F1 0.531) — report zero-shot; do NOT present the fine-tune accuracy as a gain. See §6.3.

### 8.3 Calibration & selective prediction (Task 2, held-out test n=1,002)
ECE 0.0210 → 0.0098 (T=1.3217); τ=0.80 → 5.1% Uncertain, 97.37% confident-set accuracy (vs 95.81%).

### 8.3b Subject-independent split (Task 4, held-out test n=293) — KEY FINDING
Random image-level split **96.21% acc / macro-F1 0.959** vs subject-independent **78.84% acc / macro-F1 0.648** (distracted recall 94%→27%). The random split was optimistic (identity leakage; one subject = 66% of "focused"). Recalibration on the subject-independent model: ECE 0.112 (vs 0.010), τ=0.80 defers 52% as Uncertain. See §7.

### 8.4 Table 1 regeneration — DONE (see §8.1)
All four original rows + the occlusion row are now traceable to runs + JSONs. The
No-Aug/No-HHO baseline was trained (`baseline_noaug_run`) on base-only images; rows
2 & 4 were evaluated from existing checkpoints. Key outcome: the paper's baseline
accuracies (84.1 / 94.1) were substantially wrong, and the augmentation/HHO gains are
marginal (~0.85 / ~0.05 pts), not the claimed ~10 / ~2 pts.

---

## 9. COMPLETE ARTIFACT & FILE MANIFEST

**New code — `augmentation_workspace/`:**
- `occlusion_aug.py` — occlusion augmentation (DNN→Haar→skip; approved params).
- `build_occlusion_dataset.py` — builds `yolo_dataset_occ/` (seed=42).
- `build_val_occlusion.py` — builds synthetic-occlusion val subset + clean pairs (seed=123).
- `find_occlusion_candidates.py` — ranks real hand-to-face candidates (skin heuristic).
- `make_review_sheets.py` — large review sheets for manual labelling.
- `build_real_subset.py` — builds confirmed real subsets A/B + `occlusion_real_labels.csv`.
- `models/` — res10 DNN face detector (`deploy.prototxt`, `res10_300x300_ssd_iter_140000.caffemodel`; from OpenCV official repos). **gitignored.**

**New code — `yolo_workspace/`:**
- `eval_metrics.py` — the scikit-learn metrics evaluator (all P/R/F1/confusion).
- `train_occlusion.py` — HHO + final train on `yolo_dataset_occ` (seeded).
- `calibrate.py` — temperature scaling + ECE + threshold sweep.
- `make_reliability_diagram.py` — reliability diagram.
- `review_real_subset.py` — assembles annotated real-subset review folder.
- `best_hho_params_occ.txt` — lr=0.0028228, mom=0.8424100.

**New code — `daisee_workspace/`:** `extract_daisee_frames.py`, `run_daisee_eval.py`, `train_daisee_finetune.py`, `README.md`.

**Result artifacts — `yolo_workspace/task1_results/`:** `metrics_before_aug_hho.json`, `metrics_after_occ_cleanval.json`, `metrics_before_on_synthocc.json`, `metrics_after_on_synthocc.json`, `metrics_before_on_synthocc_clean.json`, `metrics_after_on_synthocc_clean.json`, `metrics_before_real_occ_A.json`, `metrics_after_real_occ_A.json`, `metrics_before_real_occ_B.json`, `metrics_after_real_occ_B.json`, `SUMMARY.md`, and `real_subset_review/` (`tierA/`, `tierB/`, `review_tierA.jpg`, `review_tierB.jpg`, `predictions.csv`).

**Result artifacts — `yolo_workspace/task2_results/`:** `val_probs.npz`, `calibration.json`, `threshold_sweep.json`, `reliability_diagram.jpg`, `SUMMARY.md`.

**Model runs — `runs/classify/student_attention/`:** NEW: `hho_occlusion_run/` (final Task-1 model), `hho_occ_test_1..6/` (HHO trials). PRE-EXISTING (untouched): `baseline_run/`, `hho_optimized_run/`, `yolo11_optimized_run/`, `hho_test_1..6/`.

**Datasets built (all gitignored):** `yolo_dataset_occ/`, `yolo_dataset_val_synthocc/`, `yolo_dataset_val_synthocc_clean/`, `yolo_dataset_real_occ_A/`, `yolo_dataset_real_occ_B/`.

**Reference sheets (in `augmentation_workspace/`):** `occlusion_preview.jpg` (aug placement), `occlusion_candidates_sheet.jpg`, `review_sheet_1..5.jpg`, `occlusion_candidates_ranked.csv`, `occlusion_train_manifest.csv`, `occlusion_real_labels.csv`.

**Unchanged / preserved:** original `yolo_dataset/`, `augment.py`, all pre-existing runs, `final_classification.csv`, and every original ("before") number. `.gitignore` updated to exclude new model weights, occlusion/DAiSEE datasets, and video files.

---

## 10. RAW MATERIAL FOR METHODS TEXT (facts to write from, not prose to copy)
- Base model YOLOv8n-cls (nano), input 128×128, AdamW, batch 64, 15 epochs, Apple M4 / MPS.
- Augmentation pipeline: horizontal flip, colour jitter (brightness/contrast/saturation), random affine (translate ±5%, scale 0.9–1.1), occasional Gaussian noise (σ≈8) — offline, ~7,000 augmented images; PLUS Ultralytics default train-time aug incl. RandomErasing p=0.4.
- New occlusion step: face-localized (res10 DNN) lower-face rectangular occlusion, p=0.5, neutral fill, applied to 49.3% of the train set.
- HHO: population 3, iterations 2, dims = {lr∈[1e-4,1e-2], momentum∈[0.8,0.99]}, fitness = 3-epoch val top-1. (State the small budget honestly.)
- Calibration: temperature scaling (Guo et al. 2017), T fit by NLL on a held-out calibration half of val; ECE 15-bin; rejection threshold τ=0.80 on calibrated confidence.
- Sparse sampling: 1 frame / 10 s (and the DAiSEE extraction mirrors this).

---

## 11. OPEN DECISIONS FOR THE HUMAN (surface these; do not resolve them in the paper unilaterally)
1. **Table 1 regeneration — DONE (§8.1).** All rows verified. The finding that augmentation/HHO gains are marginal (and the old 84.1/94.1 numbers wrong) is significant and may require rewriting the paper's ablation/claims — a call for you + your advisor.
2. **Task 1 framing:** accept the honest robustness-analysis framing (synthetic gain + real null)? Or invest in a larger real subset (diminishing returns expected)?
3. **DAiSEE:** human to download; then zero-shot eval, then decide on optional fine-tune.
4. **Task 4:** approve the face-clustering approach to recover participants (may need a small model download), or drop the subject-independent claim.
5. **Paper wording fixes required by the data:** remove "proprietary dataset"; state the split is image-level random (not subject-independent) unless/until Task 4 is done; do not present HHO as a meaningful accuracy gain; frame occlusion as targeted-vs-generic-erasing.

## 12. EXPLICIT "DO NOT WRITE" LIST
- ❌ Do NOT use the old Table 1 P/R/F1 or the 84.1% / 94.1% baseline accuracies — they are contradicted by verified runs (§8.1). Use the regenerated Table 1.
- ❌ Do NOT claim augmentation gives ≈+10% or HHO ≈+2%. Verified: base 95.31% → +aug 96.16% (+0.85) → +HHO 96.21% (+0.05). Both are marginal.
- ❌ Do NOT claim the occlusion augmentation fixes real-world hand-on-face failures (real result is null).
- ✅ DO report the subject-independent result (§7): 78.84% acc / 0.648 macro-F1 vs the random-split 96.21% / 0.959 — always alongside the random-split number and the stated limitations (approximate face clustering, n=293, label–identity confound). ❌ Do NOT present the old 96% as the model's real-world generalization.
- ❌ Do NOT report the DAiSEE **fine-tuned** 95.24% accuracy as an improvement — it is a degenerate majority-class collapse (distracted recall 4.55%). Report the **zero-shot** result (68.05% acc / macro-F1 0.468) as the cross-dataset finding, and always with macro-F1 + per-class recall (Test is 95% focused).
- ❌ Do NOT call the dataset proprietary.
- ❌ Do NOT attribute a meaningful accuracy improvement to HHO.
- ✅ DO present Task 2 (calibration + selective prediction) as the cleanest verified contribution.
- ✅ DO mark every not-yet-run quantity as an explicit PENDING placeholder.

---

## 13. FIGURE BUNDLE (`research_image_bundle/`)

All research-relevant images are collected in the sibling folder **`research_image_bundle/`**, with a full per-image index + honesty flags in **`research_image_bundle/00_INDEX.md`**. Read that index before placing any figure. Summary map:

| File (in `research_image_bundle/`) | Report § | Suggested paper use | Flag |
|---|---|---|---|
| `01_motivation_and_existing_figures/fig6_failure_cases_MOTIVATES_task1.jpg` | §4.1 | Motivation for occlusion work | ⚠ 2 anecdotes only |
| `01_.../augmentation_grid.jpg` | §3.6, §10 | Methods: classical augmentation | ok |
| `01_.../annotation_labeling_ui.png` | §3 | Data/annotation (optional) | ok |
| `01_.../training_curves_smoothed_3models.png` | §3.4 | — | ⚠ cosmetically massaged; projected tail not real — prefer regenerating |
| `01_.../confusion_matrix_hho_model.jpg` | §4.6A | Confusion matrix | ⚠ predates verified eval; regen from JSON to match [[675,41],[35,1253]] |
| `01_.../gradcam_analysis.jpg` | — | XAI section | ok |
| `01_.../baseline_loss_curve.jpg`, `baseline_accuracy_curve.jpg`, `baseline_confusion_matrix.jpg` | §3.4 | Baseline (Aug,no-HHO) run curves | ok (top-1 96.16%, not old 94.1%) |
| `02_task1_occlusion/A_occlusion_augmentation_preview.jpg` | §4.2 | **Methods: new occlusion augmentation** | ok |
| `02_.../B_real_handface_candidates_top60.jpg` | §4.6C | Supplementary: subset sourcing | ok |
| `02_.../C_real_subset_tierA_annotated_predictions.jpg` | §4.6C | **Robustness/limitation figure** | ⚠ NULL result, not a success |
| `02_.../D_real_subset_tierB_annotated_predictions.jpg` | §4.6C | Robustness/limitation figure | ⚠ NULL result |
| `03_task2_calibration/reliability_diagram_before_after.jpg` | §5.2 | **Calibration figure (verified)** | ok — safe as-is |
| `04_task3_daisee/daisee_zeroshot_vs_finetune_HONEST.jpg` | §6 | **Cross-dataset figure** (zero-shot vs fine-tune) | ⚠ use zero-shot as the result; fine-tune shown only as imbalance-collapse caution |
| `05_task4_subject_independent/random_vs_subject_independent_HEADLINE.jpg` | §7 | **KEY FIGURE — split rigor** (96%→79%) | ok — the headline generalization finding |
| `05_task4_subject_independent/participant_clusters_montage.jpg` | §7.2 | Supplementary: face-clustering / participant recovery | ⚠ clustering is approximate |

**Pending figures (NOT in the bundle — do not fabricate):** regenerated honest Table-1 curves/confusion (after §8.4).

---

## 14. FIX 2 — EXPERIMENTAL SETUP VERIFICATION (for the "Experimental Setup" subsection)

Answers to the Fix-2 checklist. **No paper text was changed** — these are the actual figures from code/logs/checkpoints. **⚠ IMPORTANT status note:** the Fix-2 doc asked to *hold before retraining* and *not regenerate the ablation table yet*. In this project those steps were **already executed earlier** (subject-independent rebuild + retrain = §7; Table-1 regeneration = §8.1), at the author's explicit direction. So the numbers for Steps 3–4 already exist and are given below, cross-referenced — flagged here so they can be sanity-checked rather than assumed un-run.

### Step 1 — Data provenance
1. **Base (pre-augmentation) count: 3,019 — confirmed exactly.** Composition: **899 manually-annotated** (`img_000001`–`img_000899`, hand-labelled via `labeler.py`) + **2,120 from the public Kaggle "Student-engagement-dataset"** (`img_000900`–`img_003019`). ⚠ Correction: the paper's "manually annotated" is only true for 899; the 2,120 Kaggle images were **auto-labelled by source folder** (`Not Engaged`→distracted, `Engaged`→focused), not manually. Also the base is **not proprietary** (public Kaggle) — see §3.3.
2. **Unique participants: ~28** (APPROXIMATE). No participant metadata/folders exist, so identity was recovered by **face clustering** (YuNet+SFace, §7.1). 2,612 of 3,019 base images had a detectable face → 28 clusters. This is a best-effort estimate, not ground truth (SFace under-separates some low-res webcam faces).
3. **Images per participant: range 1–1,273, mean 93.3, median 53.** Highly skewed: **one dominant subject = 1,273 images (~49% of all identifiable faces)**; 5 singletons. **Leakage relevance (confirmed real):** because augmentation multiplies each base image and the deployed split is image-level random (Step 2), the same person's base + augmented variants land in both train and test.
4. **Non-reconstructable identity: 407 base images** had **no detectable face** (unidentifiable) → excluded from the subject-independent split. Additional residual uncertainty exists at fuzzy cluster boundaries (one impure merged cluster of ~2 men, §7.1) — flagged, not exact.

### Step 2 — Split methodology actually used (the run that produced 96.2% etc.)
5. **(a) Image-level random split.** `prepare_data.py` reads `final_classification.csv`, `random.shuffle`s at the **image** level, and copies 80/20 into class folders. **This leaks a person's augmented variants across train/test.** Not subject-level.
6. **Counts of that run:** train **8,015** (focused 5,105 / distracted 2,910); test/val **2,004** (focused 1,288 / distracted 716); total 10,019. **Unique people per split: not cleanly defined / not recorded** — because the split is image-level, effectively **all ~28 identifiable participants appear in BOTH train and test** (this is the leakage).
7. **No separate validation set.** The split is train + "val" only. That single **2,004-image held-out set served as BOTH the per-epoch validation set AND the final test set** (incl. McNemar's). Validation accuracy and test accuracy were reported on the **same** held-out set. (Task 2 later carved a calibration/test split *from within* that 2,004 to avoid leakage for the calibration analysis only — §5.1.)
8. **"2,004-image testing set": CONFIRMED.** = the val split (1,288 focused + 716 distracted), selected by the image-level random 80/20.

### Step 3 — Subject-independent split (ALREADY REBUILT — full detail §7)
9. Rebuilt **by participant** (whole person → one pool). Target 80/20; **achieved 88.8/11.2 (base images)** — not 80/20 because the dominant subject (49%) is forced entirely into train.
10. Excluded the **407 no-face images** (Step 1.4).
11. **Final subject-independent counts:**
    - Participants: **28 identifiable → 22 train / 6 test.**
    - Base images: 2,612 identifiable → **train 2,319 / test 293** (407 excluded).
    - Class balance — train (base): 1,669 focused / 650 distracted; test: **209 focused / 84 distracted.**
    - After re-augmentation: **train 6,957** (5,007 focused / 1,950 distracted); test kept **raw (293)**.
    - Leakage audit: max cross-pool face-centroid cosine similarity = **0.45** (one borderline pair).

### Step 4 — retrain hold
**Already retrained (§7), per the author's earlier direction — so the hold is moot.** Result on the subject-independent test: **78.84% accuracy / macro-F1 0.648** (vs image-level 96.21% / 0.959); distracted recall collapses 94%→27%. The ablation table (§8.1) was also already regenerated: verified No-Aug **95.31%** (not 84.1%), Aug **96.16%** (not 94.1%), Aug+HHO **96.21%**, YOLO11 **95.91%** — i.e. augmentation/HHO gains are marginal. **Sanity-check these before drafting.**

### Step 5 — Hardware, hyperparameters, versions
12. **Hardware:** **MacBook Air M4**, 10-core CPU, **16 GB** unified memory, macOS 15.7 (Darwin 24.6, arm64). GPU = integrated Apple M4 via **Metal/MPS**; **no NVIDIA GPU, no CUDA**. (Work began on a Dell PC, then moved to the M4; all logged runs are M4/MPS.)
13. **Training hyperparameters:** epochs **15** (final; HHO trials use 3), batch **64**, optimizer **AdamW**, input resolution **128×128**, loss = Ultralytics classification cross-entropy (default), `lrf=0.01` (no custom schedule, `cos_lr=False`). Learning rates: original HHO lr0=**0.003317** / mom 0.9542; occlusion model lr0=**0.002823** / mom 0.8424; subject-independent lr0=**0.001169** / mom 0.8112; the no-aug and aug-no-HHO baselines used AdamW defaults. Ultralytics default train-time aug (flips, HSV, **RandomErasing p=0.4**) is on for all runs.
14. **HHO settings:** population = **3 hawks**, iterations = **2** (→ 6 trial trainings × 3 epochs each), **2 dimensions** tuned: **learning rate ∈ [0.0001, 0.01]** and **momentum ∈ [0.8, 0.99]**; fitness = 3-epoch validation top-1 accuracy. (Weight decay was NOT tuned; left at default.) ⚠ This is a very small search budget — the accuracy difference vs the un-tuned baseline is within run-to-run noise (§3.5).
15. **Versions / seeds:** Python **3.9.6**, PyTorch **2.8.0**, Ultralytics **8.4.31**, OpenCV **4.13.0**, NumPy **2.0.2**, scikit-learn **1.6.1**. Seeds: the **original runs were unseeded**; all runs created this session use **seed = 42**.
16. **Inference benchmark — CORRECTION.** The paper's "14 ms/frame on Intel i5 equivalent" is **not supported** — no Intel CPU was used. Measured on the **actual hardware (Apple M4 CPU, `device=cpu`, imgsz 128, occlusion model): ≈ 7.8 ms/frame** (mean over 120 images, after warmup). Report the real chip (Apple M4) and re-benchmark on any target CPU you actually intend to claim; do not state "Intel i5."

---

## 15. FIX 3 — OUTSTANDING PAPER ITEMS (answers)

Real, verified figures for the five outstanding items. Artifacts: `yolo_workspace/task5_stats/` (`mcnemar_kappa.json`, `paired_val_predictions.npz`).

### Item 1 — Cohen's Kappa (paper's κ=0.89, §3.1 "Dataset Annotation")
- **The κ in §3.1 is INTER-ANNOTATOR agreement — it CANNOT be verified from these artifacts.** It requires two independent human labelings of the same images; only ONE label set exists (`final_classification.csv`). If a second annotator's labels for the 899-image manual subset exist on the other machine, send them and I'll compute the real κ. Otherwise the 0.89 is unverifiable and should be removed or re-sourced.
- **What IS verifiable (different statistic — label it correctly if used):** Cohen's κ between **model predictions and ground truth** on the 2,004 val set: proposed (Aug+HHO) **κ = 0.917**; occlusion 0.917; aug-no-HHO 0.916; YOLO11 0.911; no-aug baseline 0.898. This is model–GT agreement, NOT inter-annotator agreement — do not present it as annotation reliability.

### Item 2 — McNemar's test (2,004 paired val predictions) — NOW COMPUTED
Paired per-image predictions were generated for each model pair on the same 2,004 val images (continuity-corrected χ², df=1; exact binomial p also given):
| Comparison | discordant (A✓B✗ / A✗B✓) | χ² | p (exact) | Significant @0.05 |
|---|---|---|---|---|
| Aug+HHO **vs No-Aug baseline** | 33 / 15 | 6.02 | **0.013** | **YES** |
| Aug+HHO **vs Aug (no HHO)** | 10 / 9 | 0.00 | 1.000 | no |
| Aug+HHO **vs YOLO11+Aug+HHO** | 16 / 10 | 0.96 | 0.327 | no |
| +Occlusion **vs Aug+HHO** | 11 / 11 | 0.05 | 1.000 | no |

- **Honest interpretation:** the FULL pipeline (Aug+HHO) is significantly better than the raw **no-aug** baseline (p=0.013). But **HHO adds nothing significant over augmentation alone (p=1.0)**, and the proposed model is **not** significantly different from YOLO11 or from the occlusion variant. So a McNemar significance claim is only defensible for **proposed vs no-aug baseline** — state that specific comparison, not a blanket "significant improvement."

### Item 3 — Inference latency / power draw
- **Latency (measured on the actual Apple M4, imgsz 128, occlusion model, mean over 120 imgs after warmup): ≈ 7.8 ms/frame (CPU) / ≈ 7.2 ms/frame (MPS).** Use these; drop "14 ms / Intel i5 equivalent" (no Intel CPU was used — §14.16).
- **Power draw: NOT verifiable.** There is no power-measurement instrumentation in this project; the old "Battery-Life"/Joule figures were unsupported. Keep the SOTA cell **N/R** unless measured with a real hardware power meter on a stated device.

### Item 4 — Figures
- **Committed to the repo now (safe — pure plots, no faces; pull them):**
  `research_image_bundle/03_task2_calibration/reliability_diagram_before_after.jpg`,
  `.../04_task3_daisee/daisee_zeroshot_vs_finetune_HONEST.jpg`,
  `.../05_task4_subject_independent/random_vs_subject_independent_HEADLINE.jpg`,
  and **`.../01_motivation_and_existing_figures/honest_training_curves_from_logs.jpg`** — a NEW honest replacement for the flagged training-curves chart, plotted directly from the real `results.csv` logs (no smoothing/projection/clamping). Use this instead of the fabricated-tail version.
- **NOT committed (contain student faces — transfer manually via `research_image_bundle.zip`, do not put on GitHub):** occlusion augmentation preview, hand-to-face candidate/subset sheets, participant-cluster montage, Fig-6 failure cases, annotation UI, aug grid, Grad-CAM.
- Failure-cases figure: correctly captioned as anecdotal (agrees with §4.6C — the real hand-to-face subset shows no real-world gain).

### Item 5 — Ethical Statement for the face-clustering methodology (DRAFT — advisor must approve)
Face embeddings (OpenCV SFace) were used **only internally** to recover approximate participant groupings so the train/test split could be made subject-independent (preventing identity leakage). Suggested statement to adapt:
> *"To construct a subject-independent evaluation split, face embeddings were computed on the study's own webcam images solely to group images by participant. No face-recognition model was used for identification, authentication, or surveillance; no participant identities were determined, named, or linked to external data; and neither the images nor the embeddings are released. All images originate from the public Kaggle Student-Engagement dataset and the authors' own consented captures, and are used only for non-commercial research."*
This is a suggestion, not a verified fact — **your advisor should confirm the consent/usage basis before it goes in `aug.tex`.**
