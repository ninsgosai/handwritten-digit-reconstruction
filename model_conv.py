"""Convolutional autoencoder.

Encoder spatial sizes with kernel 3, stride 2, padding 1:
    28 -> 14 -> 7 -> 4
The last map is 128 x 4 x 4 = 2048 values. It is projected to the latent size.

The assignment diagram then says Dense(128) and Reshape(128, 4, 4). Those two
instructions disagree: 128 values cannot fill 128 x 4 x 4. The decoder here
projects latent_dim -> 2048 and then reshapes to (128, 4, 4).

Transposed-convolution output size is
    (input - 1) * stride - 2 * padding + kernel + output_padding.
With stride 2, padding 1, and kernel 3, the output paddings that hit the
required sizes are:
    4 -> 7   output_padding 0
    7 -> 14  output_padding 1
    14 -> 28 output_padding 1
"""

import torch
from torch import nn


class ConvAutoencoder(nn.Module):
    def __init__(self, latent_dim=16):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.encoder_conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
        )
        self.to_latent = nn.Linear(128 * 4 * 4, self.latent_dim)
        # Linear expansion to 2048, not Dense(128). The latent itself stays linear.
        self.from_latent = nn.Linear(self.latent_dim, 128 * 4 * 4)
        self.decoder_conv = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=0),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 1, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid(),
        )

    def encode(self, images):
        maps = self.encoder_conv(images)
        if maps.shape[-2:] != (4, 4):
            raise RuntimeError(f"encoder map is {tuple(maps.shape)}, expected 4x4")
        return self.to_latent(maps.view(maps.size(0), -1))

    def decode(self, latent):
        expanded = self.from_latent(latent).view(-1, 128, 4, 4)
        return self.decoder_conv(expanded)

    def forward(self, images):
        return self.decode(self.encode(images))

    def feature_maps(self, images):
        """Spatial maps after each encoder convolution, before the next layer."""
        outputs = []
        current = images
        for layer in self.encoder_conv:
            current = layer(current)
            if isinstance(layer, nn.ReLU):
                outputs.append(current)
        return outputs


def assert_shapes(latent_dim=16):
    model = ConvAutoencoder(latent_dim)
    images = torch.zeros(2, 1, 28, 28)
    maps = model.feature_maps(images)
    expected = [(2, 32, 14, 14), (2, 64, 7, 7), (2, 128, 4, 4)]
    found = [tuple(item.shape) for item in maps]
    if found != expected:
        raise RuntimeError(f"conv maps {found}, expected {expected}")
    latent = model.encode(images)
    recon = model(images)
    if latent.shape != (2, latent_dim) or recon.shape != (2, 1, 28, 28):
        raise RuntimeError(f"conv shapes latent={tuple(latent.shape)} recon={tuple(recon.shape)}")
