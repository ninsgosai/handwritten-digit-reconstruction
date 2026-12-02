"""MNIST loading, the fixed split, and the two corruption processes.

Downloaded files stay in the user cache, outside this project folder.
Pixel values come from torchvision ToTensor, which maps uint8 to [0, 1].
No extra mean/std normalization is applied.

Labels are returned by the datasets for analysis only. Training loss never
reads them.
"""

from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

DATA_ROOT = Path.home() / ".cache" / "mnist"
SPLIT_SEED = 42
TRAIN_SIZE = 54000
VAL_SIZE = 6000
BATCH_SIZE = 256

# Gaussian noise uses a standard deviation. Salt-and-pepper uses a probability.
# These are different quantities and are never substituted for each other.
GAUSSIAN_STD_TRAIN = 0.5
SALT_PEPPER_PROB_TRAIN = 0.10
GAUSSIAN_STD_EVAL = (0.3, 0.5, 0.7)
SALT_PEPPER_PROB_EVAL = (0.05, 0.10, 0.25)


def load_splits(data_root=DATA_ROOT):
    """Official 60,000 training images become 54,000 / 6,000. The 10,000 test images stay intact."""
    transform = transforms.ToTensor()
    train_full = datasets.MNIST(data_root, train=True, download=True, transform=transform)
    test_set = datasets.MNIST(data_root, train=False, download=True, transform=transform)
    if len(train_full) != TRAIN_SIZE + VAL_SIZE:
        raise RuntimeError(f"Expected 60,000 training images, found {len(train_full)}")
    if len(test_set) != 10000:
        raise RuntimeError(f"Expected 10,000 test images, found {len(test_set)}")
    generator = torch.Generator().manual_seed(SPLIT_SEED)
    train_set, val_set = random_split(train_full, [TRAIN_SIZE, VAL_SIZE], generator=generator)
    return train_set, val_set, test_set


def make_loader(dataset, shuffle, seed):
    generator = None
    if shuffle:
        generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=0,
        generator=generator,
    )
    return loader, generator


def corrupt_gaussian(images, std, generator):
    """Add N(0, std^2) noise and clip to [0, 1]. `std` is not a salt-and-pepper probability."""
    noise = torch.randn(images.shape, dtype=images.dtype, generator=generator, device="cpu")
    noisy = images.cpu() + noise * float(std)
    return torch.clamp(noisy, 0.0, 1.0).to(images.device)


def corrupt_salt_pepper(images, probability, generator):
    """Flip each pixel to salt or pepper with total probability `probability`.

    Half of the corrupted pixels become 1 and half become 0. Pixels that are
    not selected keep their original value. `probability` is not a Gaussian std.
    """
    probability = float(probability)
    if not 0.0 <= probability <= 1.0:
        raise ValueError(probability)
    draw = torch.rand(images.shape, dtype=images.dtype, generator=generator, device="cpu")
    noisy = images.cpu().clone()
    half = probability / 2.0
    noisy[draw < half] = 1.0
    noisy[(draw >= half) & (draw < probability)] = 0.0
    return noisy.to(images.device)


def corrupt_training_batch(images, generator):
    """Choose one corruption per image, with equal probability.

    Gaussian images use std 0.5. Salt-and-pepper images use probability 0.10.
    The choice is independent for every image in the batch.
    """
    gaussian = corrupt_gaussian(images, GAUSSIAN_STD_TRAIN, generator)
    salt = corrupt_salt_pepper(images, SALT_PEPPER_PROB_TRAIN, generator)
    choice = torch.rand(images.size(0), generator=generator)
    use_gaussian = (choice < 0.5).view(-1, 1, 1, 1)
    return torch.where(use_gaussian, gaussian, salt)


def fixed_corruption(images, kind, level, seed):
    """One seeded realization. The same seed and level reproduce the same pixels."""
    generator = torch.Generator().manual_seed(int(seed))
    if kind == "gaussian":
        return corrupt_gaussian(images, level, generator)
    if kind == "salt_pepper":
        return corrupt_salt_pepper(images, level, generator)
    raise ValueError(kind)


def collect_images(dataset):
    images = []
    labels = []
    for image, label in dataset:
        images.append(image)
        labels.append(int(label))
    return torch.stack(images), torch.tensor(labels, dtype=torch.long)


PREPROCESSING = {
    "normalization": "torchvision.transforms.ToTensor maps uint8 pixels to [0, 1]; no mean/std",
    "train_size": TRAIN_SIZE,
    "val_size": VAL_SIZE,
    "test_size": 10000,
    "split_seed": SPLIT_SEED,
    "official_test_used_for_training": False,
    "labels_used_in_loss": False,
    "gaussian_std_train": GAUSSIAN_STD_TRAIN,
    "salt_pepper_probability_train": SALT_PEPPER_PROB_TRAIN,
    "gaussian_std_eval": list(GAUSSIAN_STD_EVAL),
    "salt_pepper_probability_eval": list(SALT_PEPPER_PROB_EVAL),
    "training_corruption": (
        "Each training image independently uses Gaussian std 0.5 or salt-and-pepper "
        "probability 0.10, each with probability 0.5. Targets stay clean."
    ),
}
