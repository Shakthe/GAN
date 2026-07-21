"""
Regenerate the traceable 'No-Aug, No-HHO' baseline (Table 1 row 1).
Same settings as baseline_run (YOLOv8n-cls, AdamW default, 15 epochs, no HHO),
but trained on the base-images-only set (yolo_dataset_noaug: img_* only, no aug_).
Seeded. Evaluated on the canonical yolo_dataset/val (2,004) for comparability.
"""
import os
from ultralytics import YOLO

model = YOLO("yolov8n-cls.pt")
model.train(
    data=os.path.abspath("yolo_dataset_noaug"), epochs=15, imgsz=128, batch=64,
    device="mps", workers=0, optimizer="AdamW",
    project="student_attention", name="baseline_noaug_run", seed=42,
)
print("\n✅ No-Aug/No-HHO baseline -> student_attention/baseline_noaug_run/")
