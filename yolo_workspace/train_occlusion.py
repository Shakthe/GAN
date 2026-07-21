"""
Task 1, steps 3: HHO search + final train of YOLOv8n-cls on the
occlusion-augmented split (yolo_dataset_occ).

Mirrors the ORIGINAL HHO process (hho_optimizer.py): Pop=3, Iter=2, 2 dims
(lr, momentum), same bounds, 3 eval epochs per hawk, AdamW, imgsz=128,
batch=64, MPS. The ONLY differences vs the original:
  - dataset points at yolo_dataset_occ (occlusion-augmented train, clean val)
  - RNG + training are SEEDED for reproducibility (original was unseeded)
  - distinct run names (hho_occ_test_* / hho_occlusion_run) so nothing is
    overwritten.

Outputs:
  - best_hho_params_occ.txt      (lr, momentum found)
  - student_attention/hho_occ_test_{1..6}/   (HHO trial runs)
  - student_attention/hho_occlusion_run/     (final 15-epoch model)
"""

import os
import random
from ultralytics import YOLO

SEED = 42
random.seed(SEED)

POPULATION_SIZE = 3
MAX_ITER = 2
BOUNDS = [(0.0001, 0.01), (0.8, 0.99)]  # (lr, momentum)
DATASET = os.path.abspath("yolo_dataset_occ")
PROJECT = "student_attention"


def fitness(lr, momentum, run_name):
    print(f"\n--- HHO trial: LR={lr:.5f}, Mom={momentum:.3f} ({run_name}) ---")
    model = YOLO("yolov8n-cls.pt")
    res = model.train(
        data=DATASET, epochs=3, imgsz=128, batch=64, device="mps", workers=0,
        optimizer="AdamW", lr0=lr, momentum=momentum,
        project=PROJECT, name=run_name, verbose=False, seed=SEED,
    )
    return res.top1


def hho():
    print("Starting HHO on occlusion-augmented dataset...")
    hawks = [[random.uniform(*BOUNDS[0]), random.uniform(*BOUNDS[1])]
             for _ in range(POPULATION_SIZE)]
    rabbit_loc = [0.0, 0.0]
    rabbit_energy = -1.0
    run_counter = 0
    for t in range(MAX_ITER):
        for i in range(POPULATION_SIZE):
            run_counter += 1
            fit = fitness(hawks[i][0], hawks[i][1], f"hho_occ_test_{run_counter}")
            if fit > rabbit_energy:
                rabbit_energy = fit
                rabbit_loc = list(hawks[i])
        E0 = 2 * random.random() - 1
        E = 2 * E0 * (1 - (t / MAX_ITER))
        for i in range(POPULATION_SIZE):
            if abs(E) >= 1:
                q = random.random()
                rand_hawk = random.choice(hawks)
                if q >= 0.5:
                    hawks[i][0] = rand_hawk[0] - random.random() * abs(rand_hawk[0] - 2 * random.random() * hawks[i][0])
                    hawks[i][1] = rand_hawk[1] - random.random() * abs(rand_hawk[1] - 2 * random.random() * hawks[i][1])
                else:
                    hawks[i][0] = (rabbit_loc[0] - hawks[i][0]) - random.random() * (BOUNDS[0][1] - BOUNDS[0][0])
                    hawks[i][1] = (rabbit_loc[1] - hawks[i][1]) - random.random() * (BOUNDS[1][1] - BOUNDS[1][0])
            else:
                hawks[i][0] = rabbit_loc[0] - E * abs(rabbit_loc[0] - hawks[i][0])
                hawks[i][1] = rabbit_loc[1] - E * abs(rabbit_loc[1] - hawks[i][1])
            hawks[i][0] = max(min(hawks[i][0], BOUNDS[0][1]), BOUNDS[0][0])
            hawks[i][1] = max(min(hawks[i][1], BOUNDS[1][1]), BOUNDS[1][0])

    print(f"\nHHO done. Best val acc={rabbit_energy:.4f}  lr={rabbit_loc[0]:.5f}  mom={rabbit_loc[1]:.5f}")
    return rabbit_loc


if __name__ == "__main__":
    best = hho()
    with open("best_hho_params_occ.txt", "w") as f:
        f.write(f"{best[0]}\n{best[1]}")

    print("\nTraining FINAL occlusion model (15 epochs)...")
    model = YOLO("yolov8n-cls.pt")
    model.train(
        data=DATASET, epochs=15, imgsz=128, batch=64, device="mps", workers=0,
        optimizer="AdamW", lr0=best[0], momentum=best[1],
        project=PROJECT, name="hho_occlusion_run", seed=SEED,
    )
    print("\n✅ Occlusion model training complete -> student_attention/hho_occlusion_run/")
