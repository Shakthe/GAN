import torch
import os
import torchvision.utils as vutils

from gan_model import Generator
from config import *

output_dir = "synthetic_images"
os.makedirs(output_dir, exist_ok=True)

G = Generator(Z_DIM, CHANNELS_IMG, FEATURES_GEN).to(DEVICE)

if not os.path.exists(FINAL_GENERATOR_PATH):
    raise FileNotFoundError(
        f"Could not find {FINAL_GENERATOR_PATH}. "
        "Run train_gan.py first to train a model, then this script loads it."
    )

print(f"Loading generator from {FINAL_GENERATOR_PATH}...")
G.load_state_dict(torch.load(FINAL_GENERATOR_PATH, map_location=DEVICE))
G.eval()

num_images = 500
batch_size = 32
image_id = 0

print(f"Generating {num_images} synthetic images on {DEVICE}...")

with torch.no_grad():
    while image_id < num_images:
        noise = torch.randn(batch_size, Z_DIM, 1, 1).to(DEVICE)
        fake_images = G(noise)

        for img in fake_images:
            if image_id >= num_images:
                break
            save_path = os.path.join(output_dir, f"synth_{image_id:06d}.png")
            vutils.save_image(img, save_path, normalize=True)
            image_id += 1

            if image_id % 50 == 0:
                print(f"Saved {image_id}/{num_images} images...")

print(f"Done! {num_images} images saved to {output_dir}/")
