import torch
import torch.optim as optim
import torch.nn as nn
from torchvision.utils import save_image
from torch.utils.data import DataLoader
from tqdm import tqdm
import os
import time

from gan_model import Critic, Generator, initialize_weights
from dataset_loader import ImageDataset
from config import *


os.makedirs(WORKSPACE_DIR, exist_ok=True)

dataset = ImageDataset(DATASET_PATH, IMAGE_SIZE, augment=False)
loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
)

critic = Critic(CHANNELS_IMG, FEATURES_CRITIC).to(DEVICE)
gen = Generator(Z_DIM, CHANNELS_IMG, FEATURES_GEN).to(DEVICE)

opt_critic = optim.Adam(critic.parameters(), lr=CRITIC_LR, betas=(BETA1, BETA2))
opt_gen = optim.Adam(gen.parameters(), lr=GEN_LR, betas=(BETA1, BETA2))
scheduler_critic = optim.lr_scheduler.StepLR(opt_critic, step_size=20, gamma=0.5)
scheduler_gen = optim.lr_scheduler.StepLR(opt_gen, step_size=20, gamma=0.5)

fixed_noise = torch.randn(32, Z_DIM, 1, 1).to(DEVICE)
start_epoch = 0

if os.path.exists(CHECKPOINT_FILE):
    print(f"Resuming from checkpoint: {CHECKPOINT_FILE}")
    checkpoint = torch.load(CHECKPOINT_FILE, map_location=DEVICE)
    gen.load_state_dict(checkpoint['gen_state_dict'])
    critic.load_state_dict(checkpoint['critic_state_dict'])
    opt_gen.load_state_dict(checkpoint['opt_gen_state_dict'])
    opt_critic.load_state_dict(checkpoint['opt_critic_state_dict'])
    scheduler_gen.load_state_dict(checkpoint['scheduler_gen_state_dict'])
    scheduler_critic.load_state_dict(checkpoint['scheduler_critic_state_dict'])
    start_epoch = checkpoint['epoch'] + 1
    print(f"Resumed at epoch {start_epoch}.")
else:
    print("No checkpoint found. Initialising fresh model...")
    initialize_weights(critic)
    initialize_weights(gen)

print(f"Device: {DEVICE.upper()}  |  Dataset: {len(dataset)} images  |  Epochs: {start_epoch}-{EPOCHS-1}")

for epoch in range(start_epoch, EPOCHS):
    epoch_start = time.time()
    loop = tqdm(loader, leave=True)

    # Instance noise decays over training — critic learns fine details later
    noise_std = max(0.01, 0.1 * (1 - epoch / EPOCHS))

    for real in loop:
        real = real.to(DEVICE)
        current_bs = real.shape[0]

        for _ in range(CRITIC_ITERATIONS):
            noise = torch.randn(current_bs, Z_DIM, 1, 1).to(DEVICE)
            fake = gen(noise)

            # Add instance noise to prevent critic overfitting
            real_noisy = real + torch.randn_like(real) * noise_std
            fake_noisy = fake.detach() + torch.randn_like(fake) * noise_std

            critic_real = critic(real_noisy).reshape(-1)
            critic_fake = critic(fake_noisy).reshape(-1)
            loss_critic = torch.mean(nn.ReLU()(1 - critic_real)) + torch.mean(nn.ReLU()(1 + critic_fake))

            critic.zero_grad()
            loss_critic.backward()
            opt_critic.step()

        noise = torch.randn(current_bs, Z_DIM, 1, 1).to(DEVICE)
        fake = gen(noise)
        gen_fake = critic(fake).reshape(-1)
        loss_gen = -torch.mean(gen_fake)

        gen.zero_grad()
        loss_gen.backward()
        opt_gen.step()

        loop.set_description(f"Epoch [{epoch}/{EPOCHS-1}]")
        loop.set_postfix(C=f"{loss_critic.item():.2f}", G=f"{loss_gen.item():.2f}")

    elapsed = time.time() - epoch_start
    print(f"Epoch {epoch} done in {elapsed:.0f}s  |  Noise σ: {noise_std:.3f}  |  "
          f"Loss C: {loss_critic.item():.2f}  |  Loss G: {loss_gen.item():.2f}")

    scheduler_critic.step()
    scheduler_gen.step()

    if epoch % 10 == 0:
        with torch.no_grad():
            save_image(gen(fixed_noise), f"{WORKSPACE_DIR}/generated_epoch_{epoch}.png", normalize=True)
        torch.save(gen.state_dict(), f"{WORKSPACE_DIR}/generator_epoch_{epoch}.pth")

    torch.save({
        'epoch': epoch,
        'gen_state_dict': gen.state_dict(),
        'critic_state_dict': critic.state_dict(),
        'opt_gen_state_dict': opt_gen.state_dict(),
        'opt_critic_state_dict': opt_critic.state_dict(),
        'scheduler_gen_state_dict': scheduler_gen.state_dict(),
        'scheduler_critic_state_dict': scheduler_critic.state_dict(),
    }, CHECKPOINT_FILE)

    if DEVICE == "mps":
        torch.mps.empty_cache()

torch.save(gen.state_dict(), FINAL_GENERATOR_PATH)
print(f"\nTraining complete. Final generator saved to {FINAL_GENERATOR_PATH}")
