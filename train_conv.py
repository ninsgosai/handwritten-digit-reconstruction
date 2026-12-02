"""Train a clean convolutional autoencoder at a chosen latent size.

The 16-dimensional run is the required convolutional model. Latent sizes 8 and
32 repeat that run with only the latent width changed.
"""

import argparse
from pathlib import Path

import torch

from engine import DEVICE, limit_threads, set_seed, train_model
from model_conv import ConvAutoencoder, assert_shapes
from preprocess import PREPROCESSING, load_splits, make_loader

ROOT = Path(__file__).resolve().parent


def smoke_batch(latent_dim):
    assert_shapes(latent_dim)
    model = ConvAutoencoder(latent_dim).to(DEVICE)
    images = torch.rand(4, 1, 28, 28)
    recon = model(images)
    loss = torch.nn.functional.mse_loss(recon, images)
    loss.backward()
    print(
        f"conv latent {latent_dim} smoke batch ok",
        tuple(model.encode(images).shape),
        tuple(recon.shape),
        f"loss {float(loss.detach()):.4f}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--latent-dim", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.latent_dim not in (8, 16, 32):
        raise SystemExit("Latent dimension must be 8, 16, or 32")
    limit_threads()
    set_seed(args.seed)
    smoke_batch(args.latent_dim)
    set_seed(args.seed)
    train_set, val_set, _test_set = load_splits()
    train_loader, generator = make_loader(train_set, shuffle=True, seed=args.seed)
    val_loader, _unused = make_loader(val_set, shuffle=False, seed=args.seed)
    model = ConvAutoencoder(args.latent_dim)
    config = {
        "model": "conv",
        "latent_dim": args.latent_dim,
        "epochs": args.epochs,
        "batch_size": 256,
        "lr": 0.001,
        "optimizer": "adam",
        "loss": "mse_per_pixel",
        "seed": args.seed,
        "device": "cpu",
        "threads": 2,
        "corruption": "none",
        "decoder_projection": "latent_dim -> 2048, then reshape (128, 4, 4)",
        "output_padding": [0, 1, 1],
    }
    train_model(
        model,
        ROOT / "outputs" / f"conv_latent{args.latent_dim}",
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
