import torch
import torch.nn as nn


class Critic(nn.Module):
    def __init__(self, channels_img, features_d):
        super().__init__()
        self.critic = nn.Sequential(
            nn.utils.spectral_norm(nn.Conv2d(channels_img, features_d, 4, 2, 1)),
            nn.LeakyReLU(0.2),
            nn.utils.spectral_norm(nn.Conv2d(features_d, features_d * 2, 4, 2, 1)),
            nn.LeakyReLU(0.2),
            nn.utils.spectral_norm(nn.Conv2d(features_d * 2, features_d * 4, 4, 2, 1)),
            nn.LeakyReLU(0.2),
            nn.utils.spectral_norm(nn.Conv2d(features_d * 4, features_d * 8, 4, 2, 1)),
            nn.LeakyReLU(0.2),
            nn.utils.spectral_norm(nn.Conv2d(features_d * 8, features_d * 16, 4, 2, 1)),
            nn.LeakyReLU(0.2),
            nn.utils.spectral_norm(nn.Conv2d(features_d * 16, 1, 4, 2, 0)),
        )

    def forward(self, x):
        return self.critic(x)


class Generator(nn.Module):
    def __init__(self, z_dim, channels_img, features_g):
        super().__init__()
        self.gen = nn.Sequential(
            # Initial 1x1 → 4x4 projection
            nn.ConvTranspose2d(z_dim, features_g * 32, 4, 1, 0),
            nn.BatchNorm2d(features_g * 32),
            nn.ReLU(),
            # Upsample blocks — no stride, no checkerboard
            nn.Upsample(scale_factor=2),
            nn.Conv2d(features_g * 32, features_g * 16, 3, 1, 1),
            nn.BatchNorm2d(features_g * 16),
            nn.ReLU(),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(features_g * 16, features_g * 8, 3, 1, 1),
            nn.BatchNorm2d(features_g * 8),
            nn.ReLU(),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(features_g * 8, features_g * 4, 3, 1, 1),
            nn.BatchNorm2d(features_g * 4),
            nn.ReLU(),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(features_g * 4, features_g * 2, 3, 1, 1),
            nn.BatchNorm2d(features_g * 2),
            nn.ReLU(),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(features_g * 2, features_g, 3, 1, 1),
            nn.BatchNorm2d(features_g),
            nn.ReLU(),
            # Final refinement conv (no upsampling)
            nn.Conv2d(features_g, channels_img, 3, 1, 1),
            nn.Tanh(),
        )

    def forward(self, x):
        return self.gen(x)


def initialize_weights(model):
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.BatchNorm2d)):
            nn.init.normal_(m.weight.data, 0.0, 0.02)
