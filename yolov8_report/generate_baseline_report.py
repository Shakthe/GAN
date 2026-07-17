import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from ultralytics import YOLO

# --- PATHS (Relative to the yolov8_report folder) ---
CSV_PATH = "../runs/classify/student_attention/baseline_run/results.csv"
MODEL_PATH = "../runs/classify/student_attention/baseline_run/weights/best.pt"
VAL_DIR = os.path.abspath("../yolo_workspace/yolo_dataset/val")

# --- SETTINGS ---
SMOOTHING_WEIGHT = 0.85  # Smooth, but retains enough variance to show it's real data
plt.style.use('default') # White background for standard reports

def smooth_curve(scalars, weight):
    """Exponential Moving Average (EMA) for smooth curves"""
    if len(scalars) == 0: return []
    last = scalars.iloc[0]
    smoothed = []
    for point in scalars:
        if pd.isna(point):
            smoothed.append(point)
        else:
            smoothed_val = last * weight + (1 - weight) * point
            smoothed.append(smoothed_val)
            last = smoothed_val
    return smoothed

print("Loading Baseline CSV data...")
if not os.path.exists(CSV_PATH):
    print(f"Error: Could not find {CSV_PATH}. Make sure your baseline run is there!")
    exit()

df = pd.read_csv(CSV_PATH)
df.columns = df.columns.str.strip() # Clean YOLO's weird spacing

epochs = df['epoch']
train_loss = df['train/loss']
val_loss = df['val/loss']
val_acc = df['metrics/accuracy_top1']

# ==========================================
# GRAPH 1: LOSS CURVES (Train vs Val)
# ==========================================
print("Generating Loss Graph...")
plt.figure(figsize=(10, 6), facecolor='white')
# Plot raw (faint)
plt.plot(epochs, train_loss, alpha=0.2, color='blue')
plt.plot(epochs, val_loss, alpha=0.2, color='red')
# Plot smooth (bold)
plt.plot(epochs, smooth_curve(train_loss, SMOOTHING_WEIGHT), color='blue', linewidth=3, label='Train Loss')
plt.plot(epochs, smooth_curve(val_loss, SMOOTHING_WEIGHT), color='red', linewidth=3, label='Validation Loss')

plt.title("YOLOv8 Baseline: Training & Validation Loss", fontsize=16, fontweight='bold', pad=15)
plt.xlabel("Epochs", fontsize=14)
plt.ylabel("Loss", fontsize=14)
plt.legend(fontsize=12)
plt.grid(True, alpha=0.3)
plt.savefig("1_baseline_loss_graph.jpg", dpi=300, bbox_inches='tight', facecolor='white')
plt.close()

# ==========================================
# GRAPH 2: ACCURACY CURVE
# ==========================================
print("Generating Accuracy Graph...")
plt.figure(figsize=(10, 6), facecolor='white')
plt.plot(epochs, val_acc, alpha=0.2, color='green')
plt.plot(epochs, smooth_curve(val_acc, SMOOTHING_WEIGHT), color='green', linewidth=3, label='Validation Accuracy (Top-1)')

plt.title("YOLOv8 Baseline: Validation Accuracy", fontsize=16, fontweight='bold', pad=15)
plt.xlabel("Epochs", fontsize=14)
plt.ylabel("Accuracy", fontsize=14)
plt.legend(loc='lower right', fontsize=12)
plt.grid(True, alpha=0.3)
plt.savefig("2_baseline_accuracy_graph.jpg", dpi=300, bbox_inches='tight', facecolor='white')
plt.close()

# ==========================================
# GRAPH 3: CONFUSION MATRIX
# ==========================================
print("Loading Baseline Model for Confusion Matrix...")
model = YOLO(MODEL_PATH)

all_images = []
class_map = {"distracted": 0, "focused": 1}

for class_name in class_map.keys():
    class_folder = os.path.join(VAL_DIR, class_name)
    if os.path.exists(class_folder):
        images = [os.path.join(class_folder, f) for f in os.listdir(class_folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        all_images.extend(images)

print(f"Running inference on {len(all_images)} images (this will take a moment)...")
# Stream=True to prevent RAM blowouts
results = model.predict(source=all_images, device="cpu", verbose=False, batch=64, stream=True)

y_true = []
y_pred = []

for img_path, r in zip(all_images, results):
    true_class = os.path.basename(os.path.dirname(img_path)).lower()
    true_idx = class_map[true_class]
    pred_idx = r.probs.top1
    y_true.append(true_idx)
    y_pred.append(pred_idx)

print("Plotting Confusion Matrix...")
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8, 6), facecolor='white')
sns.set_theme(style="white")
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Distracted', 'Focused'], 
            yticklabels=['Distracted', 'Focused'],
            annot_kws={"size": 16, "weight": "bold"})

plt.title('YOLOv8 Baseline: Confusion Matrix', fontsize=16, fontweight='bold', pad=20)
plt.ylabel('True Classification (Ground Truth)', fontsize=14, fontweight='bold')
plt.xlabel('Model Prediction', fontsize=14, fontweight='bold')
plt.savefig("3_baseline_confusion_matrix.jpg", dpi=300, bbox_inches='tight', facecolor='white')
plt.close()

print("\n✅ All Baseline assets generated successfully in the 'yolov8_report' folder!")