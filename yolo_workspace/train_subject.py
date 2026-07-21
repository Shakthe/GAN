"""
Task 4, step 6 — HHO + final train of YOLOv8n-cls on the SUBJECT-INDEPENDENT split
(yolo_dataset_subject; occlusion-augmented train-people, raw held-out test-people).

Same HHO process as before (Pop=3, Iter=2, bounds identical, 3 epochs/trial),
seeded, distinct run names. This is the FINAL combined model:
occlusion-aware augmentation + subject-independent split.

Outputs: best_hho_params_subject.txt, student_attention/hho_subj_test_{1..6}/,
student_attention/hho_subject_indep_run/.
"""
import os
import random
from ultralytics import YOLO

SEED = 42
random.seed(SEED)
POP, ITER = 3, 2
BOUNDS = [(0.0001, 0.01), (0.8, 0.99)]
DATASET = os.path.abspath("yolo_dataset_subject")
PROJECT = "student_attention"


def fitness(lr, mom, name):
    print(f"\n--- HHO trial: LR={lr:.5f} Mom={mom:.3f} ({name}) ---")
    m = YOLO("yolov8n-cls.pt")
    r = m.train(data=DATASET, epochs=3, imgsz=128, batch=64, device="mps", workers=0,
                optimizer="AdamW", lr0=lr, momentum=mom, project=PROJECT, name=name,
                verbose=False, seed=SEED)
    return r.top1


def hho():
    hawks = [[random.uniform(*BOUNDS[0]), random.uniform(*BOUNDS[1])] for _ in range(POP)]
    rabbit, energy, k = [0.0, 0.0], -1.0, 0
    for t in range(ITER):
        for i in range(POP):
            k += 1
            fit = fitness(hawks[i][0], hawks[i][1], f"hho_subj_test_{k}")
            if fit > energy:
                energy, rabbit = fit, list(hawks[i])
        E0 = 2 * random.random() - 1
        E = 2 * E0 * (1 - t / ITER)
        for i in range(POP):
            if abs(E) >= 1:
                q = random.random(); rh = random.choice(hawks)
                if q >= 0.5:
                    hawks[i][0] = rh[0] - random.random() * abs(rh[0] - 2 * random.random() * hawks[i][0])
                    hawks[i][1] = rh[1] - random.random() * abs(rh[1] - 2 * random.random() * hawks[i][1])
                else:
                    hawks[i][0] = (rabbit[0] - hawks[i][0]) - random.random() * (BOUNDS[0][1] - BOUNDS[0][0])
                    hawks[i][1] = (rabbit[1] - hawks[i][1]) - random.random() * (BOUNDS[1][1] - BOUNDS[1][0])
            else:
                hawks[i][0] = rabbit[0] - E * abs(rabbit[0] - hawks[i][0])
                hawks[i][1] = rabbit[1] - E * abs(rabbit[1] - hawks[i][1])
            hawks[i][0] = max(min(hawks[i][0], BOUNDS[0][1]), BOUNDS[0][0])
            hawks[i][1] = max(min(hawks[i][1], BOUNDS[1][1]), BOUNDS[1][0])
    print(f"\nHHO done. best val acc={energy:.4f} lr={rabbit[0]:.5f} mom={rabbit[1]:.5f}")
    return rabbit


if __name__ == "__main__":
    best = hho()
    with open("best_hho_params_subject.txt", "w") as f:
        f.write(f"{best[0]}\n{best[1]}")
    print("\nTraining FINAL subject-independent model (15 epochs)...")
    YOLO("yolov8n-cls.pt").train(
        data=DATASET, epochs=15, imgsz=128, batch=64, device="mps", workers=0,
        optimizer="AdamW", lr0=best[0], momentum=best[1],
        project=PROJECT, name="hho_subject_indep_run", seed=SEED)
    print("\n✅ Subject-independent model -> student_attention/hho_subject_indep_run/")
