"""Train the 32-dimensional fully connected autoencoder on clean images."""

import argparse
from pathlib import Path

import torch

from engine import DEVICE, limit_threads, set_seed, train_model
from model_vanilla import VanillaAutoencoder, assert_shapes
from preprocess import PREPROCESSING, load_splits, make_loader

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "outputs" / "vanilla_latent32"


def smoke_batch():
    assert_shapes()
    model = VanillaAutoencoder().to(DEVICE)
    images = torch.rand(8, 1, 28, 28)
    recon = model(images)
    loss = torch.nn.functional.mse_loss(recon, images)
    loss.backward()
    if recon.shape != images.shape:
        raise RuntimeError(tuple(recon.shape))
    print("vanilla smoke batch ok", tuple(recon.shape), f"loss {float(loss):.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    limit_threads()
    set_seed(args.seed)
    smoke_batch()
    set_seed(args.seed)
    train_set, val_set, _test_set = load_splits()
    train_loader, generator = make_loader(train_set, shuffle=True, seed=args.seed)
    val_loader, _unused = make_loader(val_set, shuffle=False, seed=args.seed)
    model = VanillaAutoencoder()
    config = {
        "model": "vanilla",
        "latent_dim": 32,
        "epochs": args.epochs,
        "batch_size": 256,
        "lr": 0.001,
        "optimizer": "adam",
        "loss": "mse_per_pixel",
        "seed": args.seed,
        "device": "cpu",
        "threads": 2,
        "corruption": "none",
    }
    train_model(
        model,
        RUN,
        train_loader,
        val_loader,
        generator,
        args.epochs,
        args.seed,
        config,
        PREPROCESSING,
        corrupt=None,
    )


if __name__ == "__main__":
    main()
