import os
import shutil
import csv

base_dir = "/home/shakthe/dataset/images"
csv_path = "/home/shakthe/dataset/classification.csv"

focused_dir = os.path.join(base_dir, "focused")
distracted_dir = os.path.join(base_dir, "distracted")

os.makedirs(focused_dir, exist_ok=True)
os.makedirs(distracted_dir, exist_ok=True)

with open(csv_path, "r") as file:
    reader = csv.DictReader(file)

    for row in reader:

        img_name = row["image_name"]
        label = row["attention"]

        src_path = os.path.join(base_dir, img_name)

        if label == "f":
            dst_path = os.path.join(focused_dir, img_name)

        elif label == "d":
            dst_path = os.path.join(distracted_dir, img_name)

        else:
            continue

        if os.path.exists(src_path):
            shutil.copy(src_path, dst_path)

print("Dataset successfully split into focused and distracted folders.")