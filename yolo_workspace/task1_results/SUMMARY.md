# Task 1 — Occlusion-aware augmentation: results

All numbers computed with `eval_metrics.py` (scikit-learn) on the CURRENT split.
Every row traces to a `metrics_*.json` in this folder. Weighted averages shown
(closest to the paper's Table-1 style); per-class + macro are in the JSONs.

## Models
- **Before** = YOLOv8n + aug + HHO (existing): `hho_optimized_run/weights/best.pt`
- **After**  = YOLOv8n + aug + HHO + lower-face occlusion (new): `hho_occlusion_run/weights/best.pt`
  - occlusion HHO params: lr=0.002823, momentum=0.84241 (`best_hho_params_occ.txt`)
  - occlusion applied to 49.3% of train (3,948 imgs; 97.9% real face-localized via DNN res10)

## Ablation on CLEAN val (2,004 imgs) — new Table 1 row
| Model | Acc | Prec | Recall | F1 | json |
|---|---|---|---|---|---|
| Before (aug+HHO) | 96.21% | 96.20% | 96.21% | 0.9620 | metrics_before_aug_hho |
| After (aug+HHO+occlusion) | 96.21% | 96.20% | 96.21% | 0.9620 | metrics_after_occ_cleanval |

Clean accuracy is unchanged — the occlusion augmentation costs nothing on clean data.

## Synthetic occlusion robustness (1,966-img subset, face-localized)
Same image identities, clean vs synthetically lower-face-occluded.
| Model | Clean (same imgs) | Occluded | Drop under occlusion |
|---|---|---|---|
| Before (aug+HHO) | 96.29% | 94.20% | −2.09 pts |
| After (aug+HHO+occlusion) | 96.24% | 96.13% | −0.11 pts |

- Robustness gain on occluded images: **After − Before = +1.93 pts** (94.20% → 96.13%).
- The occlusion-trained model is nearly immune to lower-face occlusion (−0.11 pt) vs
  the baseline's −2.09 pt degradation.
- jsons: metrics_{before,after}_on_synthocc(.json) and _clean(.json)

## Real occlusion subset (Option 3, real part) — DONE (labels: occlusion_real_labels.csv)
Manually confirmed from top-60 candidates. All 'distracted' truth, so accuracy
== % correctly called distracted (the Fig-6 failure direction).
| Subset | n | Before acc | After acc | Δ |
|---|---|---|---|---|
| Tier A (clean hand-on-face, no phone) | 12 | 91.67% (11/12) | 91.67% (11/12) | 0.0 |
| Tier B (hand at lower face + phone)   |  8 | 100% (8/8)      | 100% (8/8)      | 0.0 |

**Honest finding: NO measurable improvement on real hand-to-face images.** Both
models are identical (same single Tier-A miss). The baseline already handles these
cases, and n is tiny (one image = 8.3%), so the set has almost no statistical
resolution. The synthetic gain does NOT transfer to a demonstrable real-world gain.

## Overall honest assessment of Task 1
- Clean accuracy: unchanged (tie) — augmentation does not hurt.
- Synthetic lower-face occlusion: clear robustness gain (+1.93 pts), BUT this tests
  robustness to our OWN gray-patch occluder (partly circular).
- Real hand-to-face test images: no demonstrable improvement; baseline already good;
  sample too small to conclude anything.
- Net: we can honestly claim "improves robustness to synthetic lower-face occlusion at
  no clean-accuracy cost." We CANNOT honestly claim it fixes the real-world hand-on-face
  failure — the evidence for that is null on the data we have.

## Integrity notes
- Ultralytics applies `erasing=0.4` (generic RandomErasing) by DEFAULT to BOTH
  models. Our contribution is TARGETED lower-face occlusion on top of that, so the
  ablation is "targeted face-occlusion vs generic-erasing-only," not "occlusion vs none."
- New runs are seeded (seed=42); the original baseline runs were unseeded, so exact
  bit-repro of the old numbers isn't possible, but the existing checkpoint reproduces
  its logged 96.21% top-1.
- Nothing existing was modified/overwritten. Original yolo_dataset/ and prior runs intact.
