from ultralytics import YOLO
import os

def main():
    # Read the exact parameters HHO found earlier
    with open("best_hho_params.txt", "r") as f:
        best_lr = float(f.readline().strip())
        best_momentum = float(f.readline().strip())

    print(f"Loading YOLO11n-cls with HHO Parameters (LR: {best_lr:.5f}, Mom: {best_momentum:.5f})...")
    # Using the brand new yolo11 nano classification model
    model = YOLO("yolo11n-cls.pt") 
    dataset_path = os.path.abspath("yolo_dataset")

    print("\nStarting YOLO11 Training on Apple MPS...")
    results = model.train(
        data=dataset_path,
        epochs=15,             # Match previous runs for a fair 3-way comparison
        imgsz=128,
        batch=64,
        device="mps",
        workers=0,
        optimizer="AdamW",
        lr0=best_lr,           
        momentum=best_momentum, 
        project="student_attention", 
        name="yolo11_optimized_run" 
    )
    print("\n✅ YOLO11 Training Complete!")

if __name__ == '__main__':
    main()