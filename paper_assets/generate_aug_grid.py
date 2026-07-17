import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageEnhance
import os
import random

# Grab a random original image
img_dir = "../images"
all_imgs = [f for f in os.listdir(img_dir) if not f.startswith("aug_")]
img_path = os.path.join(img_dir, random.choice(all_imgs))

# Load original
orig_img = Image.open(img_path).convert("RGB")

# 1. Flip
flip_img = orig_img.transpose(Image.FLIP_LEFT_RIGHT)

# 2. Color Jitter (Brightness & Contrast)
enhancer = ImageEnhance.Brightness(orig_img)
jitter_img = enhancer.enhance(1.3) # 30% brighter
enhancer = ImageEnhance.Contrast(jitter_img)
jitter_img = enhancer.enhance(0.7) # 30% less contrast

# 3. Gaussian Noise
img_array = np.array(orig_img, dtype=np.float32)
noise = np.random.normal(loc=0.0, scale=15.0, size=img_array.shape)
noisy_img = np.clip(img_array + noise, 0, 255).astype(np.uint8)
noisy_img = Image.fromarray(noisy_img)

# Plotting (Springer Compliant - Solid White Background)
fig, axes = plt.subplots(1, 4, figsize=(16, 4), facecolor='white')

images = [orig_img, flip_img, jitter_img, noisy_img]
titles = ["Original", "Horizontal Flip", "Color Jitter", "Gaussian Noise"]

for ax, img, title in zip(axes, images, titles):
    ax.imshow(img)
    ax.set_title(title, fontsize=14, fontweight='bold', pad=10)
    ax.axis('off')

plt.tight_layout()
plt.savefig("1_augmentation_grid.jpg", dpi=300, bbox_inches='tight', facecolor='white')
print("✅ Saved 1_augmentation_grid.jpg")