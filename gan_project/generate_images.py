import torch
import os
import torchvision.utils as vutils

from gan_model import Generator
from config import *

DEVICE = "cpu"

# Load trained generator
G = Generator(Z_DIM, CHANNELS_IMG, FEATURES_GEN).to(DEVICE)
G.load_state_dict(torch.load("generator.pth", map_location=DEVICE))
G.eval()

os.makedirs("synthetic_images", exist_ok=True)

num_images = 500
batch_size = 32

image_id = 0

with torch.no_grad():

    while image_id < num_images:

        noise = torch.randn(batch_size, Z_DIM, 1, 1).to(DEVICE)

        fake_images = G(noise)

        for img in fake_images:

            if image_id >= num_images:
                break

            save_path = f"synthetic_images/synth_{image_id}.png"

            vutils.save_image(img, save_path, normalize=True)

            image_id += 1

print("Synthetic dataset generated.")