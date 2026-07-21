# Task 4 — Subject-independent split (via face-clustering) + retrain: results

## Method
No participant folders exist, so participants were recovered by FACE CLUSTERING:
YuNet detection + SFace embeddings (aligned) → agglomerative clustering (cosine
dist 0.45). Whole clusters (people) assigned to DISJOINT train/test pools with a
leakage guard (move a test cluster to train if its centroid is >0.45 cos-sim to a
train cluster). Train pool re-augmented (classical + Task-1 occlusion); test pool
kept RAW. Then HHO + YOLOv8n retrain. Model: `hho_subject_indep_run`.

## Participant recovery (base = 3,019 img_* images)
- Face found / identifiable: **2,612**   |   no face / **unidentifiable (EXCLUDED): 407**
- Clusters (participants): ~28. **One dominant subject = 1,273 imgs (~49% of faces).**
- **Label–identity confound:** that dominant subject is 1,243 of 1,878 focused images
  (66% of all "focused"); "distracted" concentrates in a few other people. So the
  random-split model could exploit identity/background instead of attention cues.

## Split (subject-DISJOINT; base-image ratio)
- TRAIN people: 22 clusters, 2,319 base imgs (1,669 focused / 650 distracted)
- TEST people:  6 clusters, 293 base imgs (209 focused / 84 distracted)
- Ratio 88.8 / 11.2 (not 80/20: the dominant subject is forced into train).
- Leakage audit: max cross-pool centroid cos-sim = 0.45 (one borderline pair).
- After re-augmentation: train 6,957 imgs; test raw 293.
- HHO params: lr=0.001169, mom=0.81122.

## Results on held-out subject-independent TEST (n=293), via eval_metrics.py
| Split | Accuracy | Macro-F1 | Weighted F1 | Distracted P/R/F1 | Focused recall | Confusion |
|---|---|---|---|---|---|---|
| Random image-level (old) | 96.21% | 0.959 | 0.962 | 95.3 / 94.0 / 0.947 | 97.4% | [[673,43],[33,1255]] |
| **Subject-independent (new)** | **78.84%** | **0.648** | 0.743 | 95.8 / **27.4** / 0.426 | 99.5% | [[23,61],[1,208]] |

- **Accuracy drops 96.2% → 78.8%; macro-F1 0.959 → 0.648; distracted recall 94% → 27%.**
- The model collapses toward "focused" on unseen people (61 of 84 distracted misread).
- (Note: Ultralytics' training-internal top-1 logged 67.9% for this run; the 78.84%
  here is via `eval_metrics.py`/`predict` — the SAME method used for every other number
  in this project, so it is the apples-to-apples comparison. The gap is inference-time
  preprocessing, CenterCrop vs resize.)

## Recalibration of the final combined model (Task 2 re-run; test n≈147, NOISY)
- T = 1.281; ECE 0.1124 → 0.1052 (barely; small n). NLL 0.413 → 0.427.
- ECE is much WORSE than the random-split model (0.010) — the model is poorly
  calibrated on unseen subjects.
- Uncertainty band τ=0.80: **52.4% flagged "Uncertain"**, confident-subset accuracy 95.7%.
  I.e. the model appropriately signals low confidence on unseen people.
- json: `task4_results/calibration_subject.json`

## HONEST headline (for the paper — this is the key methodological finding)
The reported 96% was **optimistic**: under a subject-independent split the same
pipeline reaches **~79% accuracy / 0.65 macro-F1**, with distracted recall collapsing
to 27%. The random split let the model exploit per-subject identity/background (one
subject = 66% of "focused"), not generalizable attention. This is the honest answer to
Reviewer 1 (split rigor) and Reviewer 3 (generalization). Limitations to state: face
clustering is approximate (SFace poorly separates some low-res webcam faces; residual
cross-pool sim 0.45), the test set is small (293) and imbalanced, and 407 base images
were unidentifiable and excluded.
