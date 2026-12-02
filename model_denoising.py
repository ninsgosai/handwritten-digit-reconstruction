"""Denoising autoencoder.

The network is the convolutional autoencoder with latent dimension 16, including
the 16 -> 2048 decoder correction documented in model_conv.py.

Training feeds corrupted images and scores them against the clean images.
Corruption sampling lives in preprocess.corrupt_training_batch:

- Each image independently takes one of the two corruptions with probability 0.5.
- Gaussian corruption adds noise with standard deviation 0.5 and clips to [0, 1].
- Salt-and-pepper corruption flips each pixel with probability 0.10.
- The Gaussian number is a standard deviation. The salt-and-pepper number is a
  probability. Evaluation uses its own lists for the two quantities.
"""

from model_conv import ConvAutoencoder, assert_shapes as assert_conv_shapes


class DenoisingAutoencoder(ConvAutoencoder):
    def __init__(self):
        super().__init__(latent_dim=16)


def assert_shapes():
    assert_conv_shapes(16)
    model = DenoisingAutoencoder()
    images = torch_zeros()
    recon = model(images)
    if recon.shape != images.shape:
        raise RuntimeError(tuple(recon.shape))


def torch_zeros():
    import torch

    return torch.zeros(2, 1, 28, 28)
