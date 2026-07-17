import os
import random
from PIL import Image
import torchvision.transforms as T
import numpy as np
from tqdm import tqdm

# --- SETTINGS ---
IMAGE_DIR = "../images"           # Points back to your main images folder
TARGET_NEW_IMAGES = 7000          # The exact number of new images you need
VALID_EXTENSIONS = ('.jpg', '.jpeg', '.png')

print("Scanning for original images...")
# Grab ONLY the original 3,019 images (ignores hidden Mac files like .DS_Store)
# We filter out any file that starts with 'aug_' just in case you run this twice
original_images = [f for f in os.listdir(IMAGE_DIR) 
                   if f.lower().endswith(VALID_EXTENSIONS) and not f.startswith("aug_")]

print(f"Found {len(original_images)} original images to learn from.")

if len(original_images) == 0:
    print("ERROR: No images found. Check your folder structure.")
    exit()

# --- AUGMENTATION PIPELINE ---
# 1. Horizontal Flip (50% chance)
# 2. Color Jitter (Mild: 15% variation in brightness/contrast)
# 3. Random Affine (Simulates cropping/scaling by zooming in up to 10% and shifting slightly)
transform_pipeline = T.Compose([
    T.RandomHorizontalFlip(p=0.5),
    T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
    T.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.9, 1.1))
])

def add_mild_noise(image):
    """Injects mild, realistic camera static (Gaussian noise)"""
    img_array = np.array(image, dtype=np.float32)
    # Scale=8.0 keeps the noise very subtle so it doesn't destroy facial features
    noise = np.random.normal(loc=0.0, scale=8.0, size=img_array.shape) 
    noisy_img = np.clip(img_array + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(noisy_img)

print(f"Generating {TARGET_NEW_IMAGES} new augmented images...")

# --- GENERATION LOOP ---
# tqdm gives us a beautiful progress bar so you know exactly when it will finish
for i in tqdm(range(1, TARGET_NEW_IMAGES + 1), desc="Augmenting"):
    # 1. Pick a completely random image from your original 3k dataset
    rand_img_name = random.choice(original_images)
    img_path = os.path.join(IMAGE_DIR, rand_img_name)

    try:
        # 2. Open it
        img = Image.open(img_path).convert("RGB")

        # 3. Apply the structural & color transformations
        aug_img = transform_pipeline(img)

        # 4. Apply noise 50% of the time (adds variety to the dataset)
        if random.random() < 0.5:
            aug_img = add_mild_noise(aug_img)

        # 5. Save it directly into the images folder with a new sequential name
        new_name = f"aug_{i:06d}.jpg"
        save_path = os.path.join(IMAGE_DIR, new_name)
        aug_img.save(save_path, quality=95)

    except Exception as e:
        # If one image is corrupted, just skip it without crashing the whole program
        print(f"\nSkipped {rand_img_name} due to an error: {e}")

print(f"\n✅ SUCCESS! Generated {TARGET_NEW_IMAGES} images.")
print("You now have over 10,000 images in your 'images' folder.")
