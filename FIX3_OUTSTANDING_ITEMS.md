# Fix 3 — Outstanding Paper Items: Verified Answers

Standalone answers to the five outstanding items for `aug.tex` (CVIP 2026). Real,
verified figures from this project's code/logs/checkpoints — **no paper text changed.**
Artifacts: `yolo_workspace/task5_stats/mcnemar_kappa.json` + `paired_val_predictions.npz`.
(This duplicates §15 of `PAPER_HANDOFF_REPORT.md`, extracted as a standalone file.)

---

## 1. Cohen's Kappa (paper's κ = 0.89, §3.1 "Dataset Annotation")

- **The §3.1 value is INTER-ANNOTATOR agreement — it CANNOT be verified from these artifacts.** It requires two independent human labelings of the same images; only one label set exists (`final_classification.csv`).
  - → If a second annotator's labels for the 899-image manual subset exist on the other machine, send them and it can be computed. Otherwise 0.89 is unverifiable and should be removed or re-sourced.
- **Verifiable alternative (a DIFFERENT statistic — label correctly if used):** Cohen's κ between **model predictions and ground truth** on the 2,004 val set:
  | Model | κ (model vs GT) |
  |---|---|
  | Proposed (Aug+HHO) | **0.917** |
  | +Occlusion | 0.917 |
  | Aug, no HHO | 0.916 |
  | YOLO11 + Aug + HHO | 0.911 |
  | No-Aug baseline | 0.898 |
  - This is model–ground-truth agreement, **NOT** annotation reliability. Do not present it as inter-annotator κ.

## 2. McNemar's test (2,004 paired val predictions) — COMPUTED

Continuity-corrected χ² (df=1); exact-binomial p also reported.
| Comparison | discordant (A✓B✗ / A✗B✓) | χ² | p (exact) | Significant @0.05 |
|---|---|---|---|---|
| Aug+HHO **vs No-Aug baseline** | 33 / 15 | 6.02 | **0.013** | **YES** |
| Aug+HHO **vs Aug (no HHO)** | 10 / 9 | 0.00 | 1.000 | no |
| Aug+HHO **vs YOLO11+Aug+HHO** | 16 / 10 | 0.96 | 0.327 | no |
| +Occlusion **vs Aug+HHO** | 11 / 11 | 0.05 | 1.000 | no |

- **A McNemar significance claim is defensible ONLY for "proposed (Aug+HHO) vs the no-aug baseline" (p = 0.013).** State that exact comparison.
- HHO adds nothing significant over augmentation alone (p = 1.0); the proposed model is not significantly different from YOLO11 or from the occlusion variant. Do NOT make a blanket "significant improvement" claim.

## 3. Inference latency / power draw

- **Latency (Apple M4, imgsz 128, occlusion model, mean of 120 imgs after warmup): ≈ 7.8 ms/frame (CPU), ≈ 7.2 ms/frame (MPS).** Use these. Drop "14 ms / Intel i5 equivalent" — no Intel CPU was ever used.
- **Power draw: NOT verifiable.** No power instrumentation exists in this project; the old Battery-Life/Joule figures were unsupported. Keep the SOTA cell **N/R** unless measured with a real hardware power meter on a stated device.

## 4. Figures

- **Committed to the repo (pure plots, no faces — available on `git pull`):**
  - `research_image_bundle/03_task2_calibration/reliability_diagram_before_after.jpg`
  - `research_image_bundle/04_task3_daisee/daisee_zeroshot_vs_finetune_HONEST.jpg`
  - `research_image_bundle/05_task4_subject_independent/random_vs_subject_independent_HEADLINE.jpg`
  - `research_image_bundle/01_motivation_and_existing_figures/honest_training_curves_from_logs.jpg` — **NEW honest replacement** for the flagged training-curves chart, plotted from real `results.csv` (no smoothing/projection/clamping). Use this, not the fabricated-tail version.
- **NOT committed (contain student faces — transfer via `research_image_bundle.zip`, never to GitHub):** occlusion preview, hand-to-face candidate/subset sheets, participant-cluster montage, Fig-6 failure cases, annotation UI, aug grid, Grad-CAM.
- Failure-cases figure: correctly captioned as anecdotal.

## 5. Ethical Statement for the face-clustering methodology (DRAFT — advisor must approve)

Face embeddings (OpenCV SFace) were used **only internally** to group images by participant so the split could be made subject-independent (no identity leakage). Suggested wording to adapt:

> "To construct a subject-independent evaluation split, face embeddings were computed on the study's own webcam images solely to group images by participant. No face-recognition model was used for identification, authentication, or surveillance; no participant identities were determined, named, or linked to external data; and neither the images nor the embeddings are released. All images originate from the public Kaggle Student-Engagement dataset and the authors' own consented captures, and are used only for non-commercial research."

This is a suggestion, not a verified fact — **confirm the consent/usage basis with your advisor before it goes in `aug.tex`.**

---

## Still needs the paper-machine / authors (not computable here)
1. **Second-annotator labels** for a real inter-annotator κ (Item 1) — only if that data exists on the other machine.
2. **Manual transfer of `research_image_bundle.zip`** for the face-containing figures (Item 4).
3. **Advisor sign-off** on the ethical statement (Item 5).
