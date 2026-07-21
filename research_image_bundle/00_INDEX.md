# Research Image Bundle — index

Figures relevant to the CVIP resubmission, to accompany `PAPER_HANDOFF_REPORT.md`.
Filenames are descriptive; this index maps each to its report section, what it
shows, and how it should (or should NOT) be used in the paper. **Honesty flags
included — read them before using a figure.**

Faces shown are from the study's own captures + the public Kaggle base set; these
are research images already used in the paper. Do not publish outside the paper.

---

## 01_motivation_and_existing_figures/

- **fig6_failure_cases_MOTIVATES_task1.jpg** — the paper's Fig. 6 (2 "distracted"
  images misclassified as "focused", 60–67% conf; the right one is head-resting-
  on-hand). Report §4.1. This is the MOTIVATION for Task 1's occlusion augmentation.
  ⚠ It is only 2 cherry-picked anecdotes; the real hand-to-face subset (§4.6C) shows
  the baseline is not substantially failing on this pose.

- **augmentation_grid.jpg** — 4-panel view of the classical augmentation pipeline
  (flip/jitter/affine/noise). Usable as a Methods figure for the augmentation step.

- **annotation_labeling_ui.png** — the OpenCV labeling tool UI. Optional Methods/data figure.

- **training_curves_smoothed_3models.png** — val loss & accuracy for the 3 models.
  ⚠ CAUTION: this plot is cosmetically massaged (heavy EMA smoothing, 5 flat
  "projected" epochs appended past the data, and clamped y-axes to exaggerate the
  gaps). The "projection" region is NOT real data. Prefer regenerating an honest
  curve; do not present the projected tail as measured.

- **confusion_matrix_hho_model.jpg** — confusion matrix for the Aug+HHO model.
  ⚠ Predates our verified eval; our traceable confusion for that model is
  [[675,41],[35,1253]] (§4.6A / metrics_before_aug_hho.json). Prefer regenerating
  from the JSON so the figure matches the reported numbers.

- **gradcam_analysis.jpg** — Grad-CAM heatmap (explainability). Usable as-is for the XAI section.

- **baseline_loss_curve.jpg / baseline_accuracy_curve.jpg / baseline_confusion_matrix.jpg**
  — from `baseline_run` (Aug, no HHO). Honest single-run curves. Note baseline_run's
  logged top-1 is 96.16% (NOT the paper's old 94.1% "aug, no HHO" row — see report §3.4).

---

## 02_task1_occlusion/  (NEW this session)

- **A_occlusion_augmentation_preview.jpg** — 8 examples of the face-aware lower-face
  occlusion (original → occluded), all via the DNN res10 detector, incl. downward-
  tilted heads. Report §4.2. Use as the Methods figure for the new augmentation.

- **B_real_handface_candidates_top60.jpg** — the top-60 distracted val images ranked
  by the hand-near-face heuristic (candidate pool for the real subset). Report §4.6C.
  Supplementary; shows how the real subset was sourced.

- **C_real_subset_tierA_annotated_predictions.jpg** — the 12 confirmed clean hand-on-
  face test images, each captioned with ground truth + BEFORE/AFTER model predictions
  (+confidence); the one miss flagged red. Report §4.6C. This is the honest real-world
  result figure. ⚠ Both models are identical here (NULL improvement) — present as a
  robustness/limitation figure, NOT as a success.

- **D_real_subset_tierB_annotated_predictions.jpg** — the 8 confirmed hand-at-lower-
  face + phone cases, same annotation. Both models 100% (§4.6C).

---

## 03_task2_calibration/  (NEW this session)

- **reliability_diagram_before_after.jpg** — reliability diagram before (T=1, ECE
  0.0210) vs after (T=1.32, ECE 0.0098) temperature scaling, over-confidence gap
  shaded. Report §5.2. This is the calibration figure for the paper's cleanest,
  fully-verified result. Safe to use as-is.

---

## 04_task3_daisee/  (NEW this session)

- **daisee_zeroshot_vs_finetune_HONEST.jpg** — grouped bars (Accuracy, Macro-F1,
  Distracted recall, Focused recall) for zero-shot vs 10-epoch fine-tune on DAiSEE
  Test (n=1,784; 95% focused). Report §6. **This is the honest cross-dataset figure:
  it deliberately shows that fine-tuning RAISES accuracy (0.68→0.95) but COLLAPSES
  distracted recall (0.49→0.05) — a degenerate majority-class predictor.** ⚠ When
  discussing DAiSEE, use the ZERO-SHOT numbers as the cross-dataset result; present
  the fine-tune only as a cautionary imbalance finding, never as an improvement.

---

## 05_task4_subject_independent/  (NEW this session — THE KEY RESULT)

- **random_vs_subject_independent_HEADLINE.jpg** — grouped bars comparing the random
  image-level split vs the subject-independent split (same occlusion+HHO pipeline):
  accuracy 0.96→0.79, macro-F1 0.96→0.65, distracted recall 0.94→0.27. Report §7.
  **This is the headline methodological finding — the random split was optimistic
  (identity leakage). Safe to use as the main split-rigor figure.**
- **participant_clusters_montage.jpg** — sample faces per recovered participant cluster
  (face-clustering). Report §7.2. ⚠ Clustering is approximate (SFace under-separates
  some low-res webcam faces); supplementary/methods use only.

---

## Figures still PENDING (not in this bundle — do not fabricate)
- Regenerated honest Table-1 curves / confusion matrices — after report §8.4 runs.
