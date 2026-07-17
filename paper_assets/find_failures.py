from ultralytics import YOLO
import matplotlib.pyplot as plt
import cv2
import os

print("Loading model and scanning validation directories...")
model = YOLO("../runs/classify/student_attention/hho_optimized_run/weights/best.pt")
val_dir = os.path.abspath("../yolo_workspace/yolo_dataset/val")

# 1. Gather all images from the subfolders
all_images = []
class_map = {"distracted": 0, "focused": 1}

for class_name in class_map.keys():
    class_folder = os.path.join(val_dir, class_name)
    if os.path.exists(class_folder):
        images = [os.path.join(class_folder, f) for f in os.listdir(class_folder) 
                  if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        all_images.extend(images)

if not all_images:
    print("Error: Could not find any images in the validation subfolders.")
    exit()

print(f"Found {len(all_images)} images. Hunting for failure cases...")

# 2. Run prediction (Added stream=True to fix the RAM warning)
results = model.predict(source=all_images, device="cpu", verbose=False, batch=64, stream=True)

failures = []

# 3. Zip our input paths with the results so we never lose the folder name
for img_path, r in zip(all_images, results):
    # Safely extract the true class from our own input path list
    true_class = os.path.basename(os.path.dirname(img_path)).lower()
    
    # Extract the predicted class
    pred_class = r.names[r.probs.top1].lower()
    
    # If they don't match, we found a failure!
    if true_class != pred_class:
        conf = r.probs.top1conf.item() * 100
        failures.append((img_path, true_class, pred_class, conf))
        
        # We only need 2 good examples for the paper
        if len(failures) == 2: 
            break

if len(failures) < 2:
    print("Your model is too accurate! Couldn't find enough failures.")
    exit()

print("Generating failure analysis graphic...")

# 4. Plot the failures
fig, axes = plt.subplots(1, 2, figsize=(12, 6), facecolor='white')

for i, (path, true_c, pred_c, conf) in enumerate(failures):
    img = cv2.imread(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    axes[i].imshow(img)
    # Use red text to highlight the error
    axes[i].set_title(f"Ground Truth: {true_c.upper()}\nPredicted: {pred_c.upper()} ({conf:.1f}%)", 
                      fontsize=12, fontweight='bold', color='darkred', pad=10)
    axes[i].axis('off')

plt.suptitle("Failure Case Analysis: Occlusion & Lighting Artifacts", fontsize=16, fontweight='bold', y=0.98)
plt.tight_layout()

# Save with solid white background for Springer compliance
output_filename = "6_failure_cases.jpg"
plt.savefig(output_filename, dpi=300, bbox_inches='tight', facecolor='white')
print(f"✅ Saved failure analysis to {output_filename}")