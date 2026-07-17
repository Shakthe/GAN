import kagglehub
import os
import shutil

print("Fetching dataset path from Kaggle cache...")
cache_path = kagglehub.dataset_download("programmer3/student-concentration-image-dataset")

# We are going to make a fresh folder for the sorted data
target_dir = "/Users/hema/Documents/shakthe project/dataset/labeled_kaggle_dataset"

# If the folder already exists, wipe it clean to avoid merging messes
if os.path.exists(target_dir):
    shutil.rmtree(target_dir)

print(f"Copying the exact folder structure to {target_dir}...")

# This is the magic command. It copies the folders AND the images inside them.
shutil.copytree(cache_path, target_dir)

print("Done! The Kaggle classification folders are preserved.")