import torch
import torchvision
import torchvision.transforms as transforms
from torchvision.utils import save_image
from torch.utils.data import DataLoader
from tqdm import tqdm
import torch.nn as nn
import torch.optim as optim

from gan_model import Discriminator, Generator, initialize_weights
from config import *

dataset = torchvision.datasets.ImageFolder(
    root=DATASET_PATH,
    transform=transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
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
)

disc = Discriminator(CHANNELS_IMG, FEATURES_DISC).to(DEVICE)
gen = Generator(Z_DIM, CHANNELS_IMG, FEATURES_GEN).to(DEVICE)

initialize_weights(disc)
initialize_weights(gen)

opt_disc = optim.Adam(disc.parameters(), lr=LR, betas=(BETA1, 0.999))
opt_gen = optim.Adam(gen.parameters(), lr=LR, betas=(BETA1, 0.999))

criterion = nn.BCELoss()

fixed_noise = torch.randn(32, Z_DIM, 1, 1).to(DEVICE)

for epoch in range(EPOCHS):

    loop = tqdm(loader, leave=True)

    for batch_idx, (real, _) in enumerate(loop):

        real = real.to(DEVICE)

        noise = torch.randn(real.shape[0], Z_DIM, 1, 1).to(DEVICE)
        fake = gen(noise)

        disc_real = disc(real).reshape(-1)
        loss_disc_real = criterion(disc_real, torch.ones_like(disc_real))

        disc_fake = disc(fake.detach()).reshape(-1)
        loss_disc_fake = criterion(disc_fake, torch.zeros_like(disc_fake))

        loss_disc = (loss_disc_real + loss_disc_fake) / 2

        disc.zero_grad()
        loss_disc.backward()
        opt_disc.step()

        output = disc(fake).reshape(-1)
        loss_gen = criterion(output, torch.ones_like(output))

        gen.zero_grad()
        loss_gen.backward()
        opt_gen.step()

    print(f"Epoch [{epoch}/{EPOCHS}] Loss D: {loss_disc:.4f}, loss G: {loss_gen:.4f}")

    if epoch % 10 == 0:

        with torch.no_grad():

            fake = gen(fixed_noise)

            save_image(
                fake,
                f"generated_epoch_{epoch}.png",
                normalize=True
            )

torch.save(gen.state_dict(), "generator.pth")
torch.save(disc.state_dict(), "discriminator.pth")

print("Training finished.")