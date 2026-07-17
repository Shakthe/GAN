import os
import csv
import random
import shutil
from tqdm import tqdm

CSV_PATH = "../final_classification.csv"
SOURCE_IMAGE_DIR = "../images"
YOLO_DIR = "yolo_dataset"

FOLDERS = [
    f"{YOLO_DIR}/train/focused", f"{YOLO_DIR}/train/distracted",
    f"{YOLO_DIR}/val/focused", f"{YOLO_DIR}/val/distracted"
]

print("Creating YOLO folder structure...")
for folder in FOLDERS:
    os.makedirs(folder, exist_ok=True)

data = []
with open(CSV_PATH, mode='r') as file:
    reader = csv.reader(file)
    next(reader) 
    for row in reader:
        if len(row) == 2:
            data.append((row[0], row[1]))

random.shuffle(data)
split_idx = int(len(data) * 0.8)
train_data = data[:split_idx]
val_data = data[split_idx:]

def copy_images(dataset, split_name):
    for img_name, label in tqdm(dataset, desc=f"Copying {split_name} data"):
        src_path = os.path.join(SOURCE_IMAGE_DIR, img_name)
        dest_folder = os.path.join(YOLO_DIR, split_name, label.lower())
        dest_path = os.path.join(dest_folder, img_name)
        if os.path.exists(src_path):
            shutil.copy2(src_path, dest_path)

copy_images(train_data, "train")
copy_images(val_data, "val")
print(f"\n✅ Dataset Split! Train: {len(train_data)} | Val: {len(val_data)}")