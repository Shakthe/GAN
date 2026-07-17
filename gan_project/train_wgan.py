import torch
import torchvision
import torchvision.transforms as transforms
from torchvision.utils import save_image
from torch.utils.data import DataLoader
from tqdm import tqdm
import torch.optim as optim
import os

from gan_model import Critic, Generator, initialize_weights
from config import *

# Ensure output directory exists to prevent save crashes
os.makedirs(WORKSPACE_DIR, exist_ok=True)

def gradient_penalty(critic, real, fake):
    BATCH_SIZE, C, H, W = real.shape
    epsilon = torch.rand((BATCH_SIZE, 1, 1, 1)).repeat(1, C, H, W).to(DEVICE)
    interpolated_images = real * epsilon + fake * (1 - epsilon)
    mixed_scores = critic(interpolated_images)
    gradient = torch.autograd.grad(
        inputs=interpolated_images,
        outputs=mixed_scores,
        grad_outputs=torch.ones_like(mixed_scores),
        create_graph=True,
        retain_graph=True,
    )[0]
    gradient = gradient.view(gradient.shape[0], -1)
    gradient_norm = gradient.norm(2, dim=1)
    gradient_penalty = torch.mean((gradient_norm - 1) ** 2)
    return gradient_penalty

dataset = torchvision.datasets.ImageFolder(
    root=DATASET_PATH,
    transform=transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2), 
        transforms.RandomRotation(degrees=5),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.5 for _ in range(CHANNELS_IMG)],
            [0.5 for _ in range(CHANNELS_IMG)]
        ),
    ]),
)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    # pin_memory is intentionally left out here for Mac stability
)

critic = Critic(CHANNELS_IMG, FEATURES_CRITIC).to(DEVICE)
gen = Generator(Z_DIM, CHANNELS_IMG, FEATURES_GEN).to(DEVICE)

opt_critic = optim.Adam(critic.parameters(), lr=LR, betas=(BETA1, BETA2))
opt_gen = optim.Adam(gen.parameters(), lr=LR, betas=(BETA1, BETA2))

fixed_noise = torch.randn(32, Z_DIM, 1, 1).to(DEVICE)
start_epoch = 0

if os.path.exists(CHECKPOINT_FILE):
    print(f"=> Loading checkpoint from {CHECKPOINT_FILE}...")
    checkpoint = torch.load(CHECKPOINT_FILE, map_location=DEVICE)
    gen.load_state_dict(checkpoint['gen_state_dict'])
    critic.load_state_dict(checkpoint['critic_state_dict'])
    opt_gen.load_state_dict(checkpoint['opt_gen_state_dict'])
    opt_critic.load_state_dict(checkpoint['opt_critic_state_dict'])
    start_epoch = checkpoint['epoch'] + 1
    print(f"=> Successfully restored! Resuming from epoch {start_epoch}.")
else:
    print("=> No checkpoint found. Starting fresh...")
    initialize_weights(critic)
    initialize_weights(gen)

print(f"Training on device: {DEVICE.upper()}")

for epoch in range(start_epoch, EPOCHS):
    loop = tqdm(loader, leave=True)
    
    for batch_idx, (real, _) in enumerate(loop):
        real = real.to(DEVICE)

        for _ in range(CRITIC_ITERATIONS):
            noise = torch.randn(real.shape[0], Z_DIM, 1, 1).to(DEVICE)
            fake = gen(noise)
            critic_real = critic(real).reshape(-1)
            critic_fake = critic(fake).reshape(-1)
            gp = gradient_penalty(critic, real, fake)
            
            loss_critic = (-(torch.mean(critic_real) - torch.mean(critic_fake)) + LAMBDA_GP * gp)

            critic.zero_grad()
            loss_critic.backward(retain_graph=True)
            opt_critic.step()

        gen_fake = critic(fake).reshape(-1)
        loss_gen = -torch.mean(gen_fake)

        gen.zero_grad()
        loss_gen.backward()
        opt_gen.step()

    print(f"Epoch [{epoch}/{EPOCHS}] Loss Critic: {loss_critic:.4f}, Loss Gen: {loss_gen:.4f}")

    if epoch % 10 == 0:
        with torch.no_grad():
            fake = gen(fixed_noise)
            save_image(fake, f"{WORKSPACE_DIR}/generated_epoch_{epoch}.png", normalize=True)

    checkpoint = {
        'epoch': epoch,
        'gen_state_dict': gen.state_dict(),
        'critic_state_dict': critic.state_dict(),
        'opt_gen_state_dict': opt_gen.state_dict(),
        'opt_critic_state_dict': opt_critic.state_dict(),
    }
    torch.save(checkpoint, CHECKPOINT_FILE)

print("Training finished.")
torch.save(gen.state_dict(), f"{WORKSPACE_DIR}/final_generator_mac.pth")