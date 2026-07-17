import cv2
import os
import csv

# --- SETTINGS ---
IMAGE_DIR = "images"
CSV_FILE = "final_classification.csv"
VALID_EXTENSIONS = ('.jpg', '.jpeg', '.png')

# 1. Get all images and sort them alphabetically so the order NEVER changes
print("Scanning images...")
all_images = [f for f in os.listdir(IMAGE_DIR) if f.lower().endswith(VALID_EXTENSIONS)]
all_images.sort()
total_images = len(all_images)

if total_images == 0:
    print("ERROR: No images found in the 'images' folder.")
    exit()

# 2. Load existing progress if the CSV already exists
labels = {}
if os.path.exists(CSV_FILE):
    print(f"Found existing {CSV_FILE}. Loading progress...")
    with open(CSV_FILE, mode='r') as file:
        reader = csv.reader(file)
        header = next(reader, None) # Skip header
        for row in reader:
            if len(row) == 2:
                labels[row[0]] = row[1]
    print(f"Loaded {len(labels)} existing labels.")

# 3. Find the first unannotated image to start from
start_index = 0
for i, img_name in enumerate(all_images):
    if img_name not in labels:
        start_index = i
        break

print("\n=== CONTROLS ===")
print("[ f ] - Mark as FOCUSED and go to next")
print("[ d ] - Mark as DISTRACTED and go to next")
print("[ n ] - Skip to NEXT image")
print("[ b ] - Go BACK to previous image")
print("[ q ] - SAVE progress and QUIT")
print("================\n")

# 4. The GUI Loop
i = start_index
cv2.namedWindow("Image Labeler", cv2.WINDOW_NORMAL)

while i < total_images:
    img_name = all_images[i]
    img_path = os.path.join(IMAGE_DIR, img_name)
    
    # Read the image
    img = cv2.imread(img_path)
    if img is None:
        print(f"Warning: Could not read {img_name}. Skipping.")
        i += 1
        continue

    # Resize for comfortable viewing (does not affect the actual saved file)
    display_img = cv2.resize(img, (512, 512), interpolation=cv2.INTER_NEAREST)

    # Check if it already has a label
    current_label = labels.get(img_name, "UNLABELED")
    
    # Add text overlay for progress and current label
    progress_text = f"{i + 1} / {total_images} | {img_name}"
    label_text = f"Status: {current_label.upper()}"
    
    # Text shadow/outline for readability
    cv2.putText(display_img, progress_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3)
    cv2.putText(display_img, progress_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
    
    color = (0, 255, 0) if current_label == "focused" else (0, 0, 255) if current_label == "distracted" else (0, 255, 255)
    cv2.putText(display_img, label_text, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 3)
    cv2.putText(display_img, label_text, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    # Show the image
    cv2.imshow("Image Labeler", display_img)
    
    # Wait for key press
    key = cv2.waitKey(0) & 0xFF

    if key == ord('f'):
        labels[img_name] = "focused"
        i += 1
    elif key == ord('d'):
        labels[img_name] = "distracted"
        i += 1
    elif key == ord('n'):
        i += 1
    elif key == ord('b'):
        i = max(0, i - 1)
    elif key == ord('q'): 
        break
    else:
        print("Invalid key. Use f, d, n, b, or q.")

# 5. Save the data cleanly when 'q' is pressed or we reach the end
print("\nSaving progress...")
with open(CSV_FILE, mode='w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(["image_name", "attention"])
    # Save in alphabetical order
    for img_name in all_images:
        if img_name in labels:
            writer.writerow([img_name, labels[img_name]])

cv2.destroyAllWindows()
print(f"✅ Progress saved to {CSV_FILE}. You have labeled {len(labels)} out of {total_images} images.")