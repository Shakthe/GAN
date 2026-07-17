# AGENTS.md — Student Attention Classification Dataset

## Project

Computer vision binary classification (focused vs distracted) from face images. Compares YOLOv8n-cls baseline, HHO-optimized YOLOv8n-cls, YOLO11n-cls, with GAN-based data augmentation.

## Environment

- **Python 3.9.6** venv at `./venv/`
- **No requirements.txt** — deps: `ultralytics`, `torch`, `torchvision`, `opencv-python`, `matplotlib`, `seaborn`, `scikit-learn`, `pandas`, `Pillow`, `numpy`, `tqdm`, `kagglehub`
- Activate: `source venv/bin/activate`
- Apple Silicon (MPS). All scripts assume `DEVICE="mps"` or auto-detect.
- **No tests, no CI, no linting/formatting configs.**

## Key scripts by workspace

All run via `python <script.py>` from this root (or from the script's directory for yolo_workspace/ scripts).

### Dataset pipeline
| Script | Purpose |
|--------|---------|
| `download_dataset.py` | Downloads Kaggle dataset via `kagglehub` → `labeled_kaggle_dataset/` |
| `merge_dataset.py` | Walks Kaggle folders, auto-labels (Engaged=f, Not Engaged=d), copies to `images/` as `img_000900+`, appends to `classification.csv` |
| `labeler.py` | OpenCV GUI labeler, labels as full words `focused`/`distracted`, saves `final_classification.csv`. Controls: `f`=focused, `d`=distracted, `n`=next, `b`=back, `q`=quit |
| `split_dataset.py` | Splits `images/` into `focused/`/`distracted/` subdirs (uses hardcoded `/home/shakthe/dataset/images` path — edit before running) |

### GAN workspace (`gan_project/`)
| Script | Purpose |
|--------|---------|
| `config.py` | All hyperparams: IMAGE_SIZE=128, Z_DIM=128, BATCH_SIZE=32, EPOCHS=300, LR=0.0001, LAMBDA_GP=10. **NUM_WORKERS must be 0 on Mac**. |
| `dataset_loader.py` | PyTorch loader, normalizes to [-1, 1] |
| `gan_model.py` | Critic (6 conv layers, InstanceNorm) + Generator (6 transposed conv, BatchNorm) |
| `train_wgan.py` | **Preferred**: WGAN-GP with gradient penalty, checkpoint resume, data aug (flip, color jitter, rotation). Saves `final_generator_mac.pth` |
| `train_gan.py` | **Primary**: SN-GAN (spectral norm critic, hinge loss), LR scheduler, no aug. Thermal-optimized (batch=64, critic=1). Saves `final_generator.pth` |
| `generate_images.py` | Loads saved generator → 500 images in `synthetic_images/` |

### Augmentation workspace (`augmentation_workspace/`)
| Script | Purpose |
|--------|---------|
| `augment.py` | Generates 7,000 augmented images (`aug_000001.jpg`…) with flip, color jitter, affine, Gaussian noise |

### YOLO workspace (`yolo_workspace/`)
Pipeline order: **prepare_data → hho_optimizer → train_baseline / train_optimized / train_yolo11**
| Script | Purpose |
|--------|---------|
| `prepare_data.py` | Reads `final_classification.csv`, 80/20 train/val split, copies to `yolo_dataset/train|val/{focused,distracted}/` |
| `hho_optimizer.py` | Harris Hawks Optimization for LR & momentum. **Pop=3, Iter=2** (low for Mac). Trains 3 eval epochs per hawk. Outputs `best_hho_params.txt` |
| `train_baseline.py` | YOLOv8n-cls default (lr=0.01, momentum=0.937), 15 epochs → `student_attention/baseline_run/` |
| `train_optimized.py` | YOLOv8n-cls with HHO best params → `student_attention/hho_optimized_run/` |
| `train_yolo11.py` | YOLO11n-cls with HHO best params → `student_attention/yolo11_optimized_run/` |
| `test_inference.py` | Loads best model, runs on random val image, prints class + confidence |
| `live_demo.py` | Webcam demo, 3-state UI (viewfinder→loading→result), green/red overlay |
| `plot_smooth_curves.py` | EMA-smoothed val loss & accuracy comparison from `results.csv` |

### Paper assets (`paper_assets/`)
| Script | Purpose |
|--------|---------|
| `generate_aug_grid.py` | 4-panel augmentation figure |
| `generate_conf_matrix.py` | Confusion matrix heatmap from HHO-optimized model |
| `generate_gradcam.py` | Grad-CAM using layer 8 (C2f). **MPS doesn't support backward hooks** — script has CPU fallback |
| `find_failures.py` | 2 misclassification examples → `6_failure_cases.jpg` |

### YOLOv8 report (`yolov8_report/`)
| Script | Purpose |
|--------|---------|
| `generate_baseline_report.py` | Loss curves + accuracy + confusion matrix from baseline run |

## CSV label conventions

- `classification.csv`: columns `image_name,attention,description` — uses **`f`/`d`** short codes
- `final_classification.csv`: columns `image_name,attention` — uses **`focused`/`distracted`** full words
- YOLO pipeline reads `final_classification.csv`

## Data layout

| Source | Range | Count |
|--------|-------|-------|
| Original manual labels | `img_000001.jpg`–`img_000899.jpg` | ~899 |
| Kaggle merge | `img_000900.jpg`–`img_003019.jpg` | ~2120 |
| Augmented | `aug_000001.jpg`–`aug_007000.jpg` | 7000 |

## Known quirks

- `split_dataset.py` has hardcoded `/home/shakthe/dataset/images` — will fail without editing
- `dataset_loader.py` uses `num_workers=2` while `config.py` says `NUM_WORKERS=0` — override if spawning issues on Mac
- HHO optimizer uses low pop/iter for Mac speed — bump for real search
- Results artifacts (`runs/`) may be missing or stale; re-run training to regenerate
- Grad-CAM (`generate_gradcam.py`) needs CPU fallback on MPS
- `labeled_kaggle_dataset/` is source Kaggle tree; not needed for YOLO pipeline after `merge_dataset.py` and `prepare_data.py` have been run
