import torch
from ultralytics import YOLO
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import os

print("Loading model and gathering images...")
# Force CPU to avoid any MPS memory quirks during bulk validation
model = YOLO("../runs/classify/student_attention/hho_optimized_run/weights/best.pt")
val_dir = os.path.abspath("../yolo_workspace/yolo_dataset/val")

y_true = []
y_pred = []

# YOLO sorts classes alphabetically by default: distracted=0, focused=1
class_map = {"distracted": 0, "focused": 1} 

# 1. Explicitly dive into the subfolders to get the images
for class_name in class_map.keys():
    class_folder = os.path.join(val_dir, class_name)
    
    if not os.path.exists(class_folder):
        print(f"Warning: Could not find {class_folder}")
        continue
        
    # Grab all image paths in this specific folder
    images = [os.path.join(class_folder, f) for f in os.listdir(class_folder) 
              if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    print(f"Processing {len(images)} images for the '{class_name.upper()}' class...")
    
    # 2. Run prediction on the list of images
    results = model.predict(source=images, device="cpu", verbose=False, batch=64)
    
    # 3. Log the ground truth vs prediction
    for r in results:
        true_idx = class_map[class_name]
        pred_idx = r.probs.top1
        
        y_true.append(true_idx)
        y_pred.append(pred_idx)

print("Generating Springer-compliant heatmap...")

# Generate Matrix
cm = confusion_matrix(y_true, y_pred)

# Plotting
plt.figure(figsize=(8, 6), facecolor='white')
sns.set_theme(style="white")

# Plot the heatmap
ax = sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                 xticklabels=['Distracted', 'Focused'], 
                 yticklabels=['Distracted', 'Focused'],
                 annot_kws={"size": 16, "weight": "bold"})

# Formatting for academic paper
plt.title('Validation Confusion Matrix', fontsize=18, fontweight='bold', pad=20)
plt.ylabel('True Classification (Ground Truth)', fontsize=14, fontweight='bold')
plt.xlabel('Model Prediction', fontsize=14, fontweight='bold')

# Ensure solid background for Springer compliance
output_filename = "4_confusion_matrix.jpg"
plt.savefig(output_filename, dpi=300, bbox_inches='tight', facecolor='white')
print(f"✅ Saved perfectly formatted matrix to {output_filename}")