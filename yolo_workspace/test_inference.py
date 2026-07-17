import os
import random
from ultralytics import YOLO

# 1. Load your final HHO optimized weights using the ABSOLUTE path
model_path = "/Users/hema/Documents/shakthe project/dataset/runs/classify/student_attention/hho_optimized_run/weights/best.pt"
model = YOLO(model_path)

# 2. Automatically grab a random image from the validation set
val_dir = "yolo_dataset/val"
# Pick a random class folder
random_class = random.choice(["focused", "distracted"])
class_dir = os.path.join(val_dir, random_class)

# Get all images in that folder and pick one
images = [f for f in os.listdir(class_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
test_image_name = random.choice(images)
test_image_path = os.path.join(class_dir, test_image_name)

print(f"Analyzing Image: {test_image_path}...\n")

# 3. Run the prediction
results = model(test_image_path)

# 4. Display results
for r in results:
    top_class_idx = r.probs.top1
    confidence = r.probs.top1conf.item() * 100
    class_name = r.names[top_class_idx]

    print("\n====================================")
    print(f"TRUTH (Folder): {random_class.upper()}")
    print(f"PREDICTION:     {class_name.upper()}")
    print(f"CONFIDENCE:     {confidence:.2f}%")
    print("====================================\n")