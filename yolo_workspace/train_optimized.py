from ultralytics import YOLO
import os

def main():
    # Read the parameters HHO found
    with open("best_hho_params.txt", "r") as f:
        best_lr = float(f.readline().strip())
        best_momentum = float(f.readline().strip())

    print(f"Loading YOLOv8n-cls with HHO Parameters (LR: {best_lr:.5f}, Mom: {best_momentum:.5f})...")
    model = YOLO("yolov8n-cls.pt")
    dataset_path = os.path.abspath("yolo_dataset")

    results = model.train(
        data=dataset_path,
        epochs=15,             # Match baseline epochs for fair comparison
        imgsz=128,
        batch=64,
        device="mps",
        workers=0,
        optimizer="AdamW",
        lr0=best_lr,           # Injecting HHO Learning Rate
        momentum=best_momentum, # Injecting HHO Momentum
        project="student_attention", 
        name="hho_optimized_run" 
    )
    print("\n✅ Final Optimized Training Complete!")

if __name__ == '__main__':
    main()