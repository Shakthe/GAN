from ultralytics import YOLO
import os

def main():
    print("Loading Baseline YOLOv8n-cls...")
    model = YOLO("yolov8n-cls.pt")
    dataset_path = os.path.abspath("yolo_dataset")

    print("\nStarting Baseline Training on Apple MPS...")
    results = model.train(
        data=dataset_path,
        epochs=15,             # 15 epochs is enough for a baseline comparison
        imgsz=128,
        batch=64,
        device="mps",
        workers=0,
        optimizer="AdamW",     # Standard baseline optimizer
        project="student_attention", 
        name="baseline_run"    # Saves to student_attention/baseline_run/
    )
    print("\n✅ Baseline Training Complete!")

if __name__ == '__main__':
    main()