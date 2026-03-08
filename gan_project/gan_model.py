import torch
import torch.nn as nn


class Critic(nn.Module):

    def __init__(self, channels_img, features_d):
        super().__init__()

        self.critic = nn.Sequential(

            nn.Conv2d(channels_img, features_d, 4, 2, 1),
            nn.LeakyReLU(0.2),

            nn.Conv2d(features_d, features_d * 2, 4, 2, 1),
            nn.InstanceNorm2d(features_d * 2),
            nn.LeakyReLU(0.2),

            nn.Conv2d(features_d * 2, features_d * 4, 4, 2, 1),
            nn.InstanceNorm2d(features_d * 4),
            nn.LeakyReLU(0.2),

            nn.Conv2d(features_d * 4, features_d * 8, 4, 2, 1),
            nn.InstanceNorm2d(features_d * 8),
            nn.LeakyReLU(0.2),

            nn.Conv2d(features_d * 8, 1, 4, 2, 0)
        )

    def forward(self, x):
        return self.critic(x)


class Generator(nn.Module):

    def __init__(self, z_dim, channels_img, features_g):
        super().__init__()

        self.gen = nn.Sequential(

            nn.ConvTranspose2d(z_dim, features_g * 16, 4, 1, 0),
            nn.BatchNorm2d(features_g * 16),
            nn.ReLU(),

            nn.ConvTranspose2d(features_g * 16, features_g * 8, 4, 2, 1),
            nn.BatchNorm2d(features_g * 8),
            nn.ReLU(),

            nn.ConvTranspose2d(features_g * 8, features_g * 4, 4, 2, 1),
            nn.BatchNorm2d(features_g * 4),
            nn.ReLU(),

            nn.ConvTranspose2d(features_g * 4, features_g * 2, 4, 2, 1),
            nn.BatchNorm2d(features_g * 2),
            nn.ReLU(),

            nn.ConvTranspose2d(features_g * 2, channels_img, 4, 2, 1),
            nn.Tanh()
        )

    def forward(self, x):
        return self.gen(x)


def initialize_weights(model):

    for m in model.modules():

        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.BatchNorm2d)):

            nn.init.normal_(m.weight.data, 0.0, 0.02)