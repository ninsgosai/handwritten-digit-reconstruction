"""Fully connected autoencoder.

The brief writes the decoder as starting at Dense(32). That 32 is the latent
vector already produced by the encoder, not a second projection. The network
implemented here is exactly:

784 -> 512 -> 256 -> 128 -> 32
32 -> 128 -> 256 -> 512 -> 784

Hidden layers use ReLU. The 32-unit latent layer is linear. The output is sigmoid.
"""

import torch
from torch import nn


class VanillaAutoencoder(nn.Module):
    latent_dim = 32

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(784, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, self.latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(self.latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, 784),
            nn.Sigmoid(),
        )

    def encode(self, images):
        return self.encoder(images.view(images.size(0), -1))

    def decode(self, latent):
        flat = self.decoder(latent)
        return flat.view(-1, 1, 28, 28)

    def forward(self, images):
        return self.decode(self.encode(images))


def assert_shapes():
    model = VanillaAutoencoder()
    images = torch.zeros(4, 1, 28, 28)
    latent = model.encode(images)
    recon = model(images)
    if latent.shape != (4, 32) or recon.shape != (4, 1, 28, 28):
        raise RuntimeError(f"vanilla shapes latent={tuple(latent.shape)} recon={tuple(recon.shape)}")
    if not torch.all((recon >= 0) & (recon <= 1)):
        raise RuntimeError("vanilla sigmoid output left [0, 1]")
