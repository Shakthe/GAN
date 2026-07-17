import os
import re
import shutil
import csv

# --- PATHS ---
# Assuming you run this from the 'dataset' directory
source_base = "labeled_kaggle_dataset/Student Dataset/Student-engagement-dataset"
target_dir = "images"
csv_file = "classification.csv"

print("Gathering and sorting images from Kaggle folders...")

all_files = []

# 1. Walk through the Kaggle subfolders
for root, dirs, files in os.walk(source_base):
    for file in files:
        if file.lower().endswith(('.png', '.jpg', '.jpeg')):
            
            # 2. Auto-Labeling based on the folder it came from
            # Maps "Engaged" (Focused, Confused, Frustrated) to 'f' 
            # Maps "Not Engaged" (Bored, Drowsy, Looking Away) to 'd'
            if "Not Engaged" in root:
                label = 'd'
            else:
                label = 'f'

            full_path = os.path.join(root, file)
            
            # 3. Extract the number from the creator's filename for sorting
            numbers = re.findall(r'\d+', file)
            sort_key = int(numbers[0]) if numbers else 999999
            
            all_files.append({
                'path': full_path,
                'file': file,
                'label': label,
                'sort_key': sort_key
            })

# 4. Sort files to maintain the creator's numerical order
all_files.sort(key=lambda x: x['sort_key'])

print(f"Found {len(all_files)} images. Merging into '{target_dir}' and updating '{csv_file}'...")

start_idx = 900
success_count = 0

# 5. Copy, Rename, and append to your classification mapping
with open(csv_file, 'a', newline='') as f:
    writer = csv.writer(f)
    
    for item in all_files:
        # Format the new name: e.g., img_000900.jpg
        ext = os.path.splitext(item['file'])[1]
        new_name = f"img_{start_idx:06d}{ext}"
        target_path = os.path.join(target_dir, new_name)
        
        # Copy the file to your main images folder
        shutil.copy2(item['path'], target_path)
        
        # Append the new image and its label to your CSV
        writer.writerow([new_name, item['label']])
        
        start_idx += 1
        success_count += 1

print(f"Success! {success_count} images moved and labeled. Your dataset is now massive.")