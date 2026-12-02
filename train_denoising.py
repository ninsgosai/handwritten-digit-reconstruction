"""Train the convolutional denoiser. Inputs are corrupted. Targets stay clean.

Validation uses one corruption of the validation images, seeded and rebuilt
the same way on every epoch and on resume, so checkpoint selection is not
thrown off by a new draw. Training still draws a fresh corruption every batch
from the torch RNG, which is stored in the resumable checkpoint.
"""

import argparse
from pathlib import Path

import torch

from engine import DEVICE, limit_threads, set_seed, train_model
from model_denoising import DenoisingAutoencoder, assert_shapes
from preprocess import PREPROCESSING, collect_images, corrupt_training_batch, fixed_corruption, load_splits, make_loader

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "outputs" / "denoising_latent16"
VAL_CORRUPTION_SEED = 7001


class FixedCorruptLoader:
    """Yield the same corrupted inputs with the clean images as the loss target.

    The training engine corrupts only when a corrupt function is passed. For
    validation we pass the corrupted picture in place of the image and compare
    it with itself if we are not careful. This loader instead returns
    (corrupted, clean) and the engine's label slot is unused. A small adapter
    below maps that pair back to the engine's (input, target) convention.
    """


def validation_batches(val_set):
    clean, _labels = collect_images(val_set)
    noisy = fixed_corruption(clean, "gaussian", 0.5, VAL_CORRUPTION_SEED)
    # Half the fixed validation corruption is replaced with salt-and-pepper so
    # both training corruptions affect model selection. The replacement is
    # seeded and stable. It is not a second random draw each epoch.
    salt = fixed_corruption(clean, "salt_pepper", 0.10, VAL_CORRUPTION_SEED + 1)
    use_salt = torch.arange(clean.size(0)) % 2 == 0
    mixed = noisy.clone()
    mixed[use_salt] = salt[use_salt]
    return mixed, clean


class PairedLoader:
    def __init__(self, inputs, targets, batch_size):
        self.inputs = inputs
        self.targets = targets
        self.batch_size = batch_size

    def __iter__(self):
        for start in range(0, self.inputs.size(0), self.batch_size):
            end = start + self.batch_size
            yield self.inputs[start:end], self.targets[start:end]


def train_corrupt(images):
    return corrupt_training_batch(images, None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    limit_threads()
    set_seed(args.seed)
    assert_shapes()
    model = DenoisingAutoencoder().to(DEVICE)
    clean = torch.rand(4, 1, 28, 28)
    noisy = corrupt_training_batch(clean, torch.Generator().manual_seed(0))
    recon = model(noisy)
    loss = torch.nn.functional.mse_loss(recon, clean)
    loss.backward()
    print("denoising smoke batch ok", tuple(recon.shape), f"loss {float(loss.detach()):.4f}", flush=True)
    set_seed(args.seed)
    train_set, val_set, _test_set = load_splits()
    train_loader, generator = make_loader(train_set, shuffle=True, seed=args.seed)
    model = DenoisingAutoencoder()
    noisy_val, clean_val = validation_batches(val_set)
    # The shared engine reconstructs its input toward that same tensor. Wrap
    # the fixed pair so the input is noisy and the tensor used as the target
    # is clean. See DenoisingLoop below.
    val_loader = DenoisingValidation(noisy_val, clean_val, 256)
    config = {
        "model": "denoising",
        "latent_dim": 16,
        "epochs": args.epochs,
        "batch_size": 256,
        "lr": 0.001,
        "optimizer": "adam",
        "loss": "mse_per_pixel_clean_target",
        "seed": args.seed,
        "device": "cpu",
        "threads": 2,
        "corruption": PREPROCESSING["training_corruption"],
        "val_corruption_seed": VAL_CORRUPTION_SEED,
        "decoder_projection": "16 -> 2048, then reshape (128, 4, 4)",
        "output_padding": [0, 1, 1],
    }
    train_denoising(
        model,
        train_loader,
        val_loader,
        generator,
        args.epochs,
        config,
    )


class DenoisingValidation:
    def __init__(self, noisy, clean, batch_size):
        self.noisy = noisy
        self.clean = clean
        self.batch_size = batch_size

    def __iter__(self):
        for start in range(0, self.noisy.size(0), self.batch_size):
            end = start + self.batch_size
            yield self.noisy[start:end], self.clean[start:end]


def train_denoising(model, train_loader, val_loader, generator, epochs, config):
    """Same checkpoint rules as the shared loop, with clean targets for noisy inputs."""
    from engine import acquire_run, release_run, run_epoch
    import os
    import time
    import torch

    run_dir = RUN
    lock = acquire_run(run_dir)
    try:
        # Reuse the shared writer by calling train_model would compare the
        # reconstruction to the input. Denoising must compare to the clean image.
        # The loop below mirrors engine.train_model and adds the clean target.
        from engine import _append_history, _capture_rng, _history_rows, _restore_rng

        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        history_path = run_dir / "history.csv"
        last_path = run_dir / "last.pt"
        best_path = run_dir / "best.pt"
        start_epoch = 1
        best_loss = float("inf")
        best_epoch = 0
        if last_path.exists():
            checkpoint = torch.load(last_path, map_location="cpu", weights_only=False)
            if checkpoint["config"] != config:
                raise SystemExit(f"Refusing to overwrite a different run in {run_dir}")
            rows = _history_rows(history_path)
            if len(rows) != checkpoint["epoch"]:
                raise SystemExit("History and checkpoint epoch disagree. Nothing was overwritten.")
            if checkpoint["epoch"] >= epochs:
                print(f"{run_dir.name} already has {epochs} epochs. Checkpoints were left unchanged.", flush=True)
                return
            model.load_state_dict(checkpoint["model_state"])
            optimizer.load_state_dict(checkpoint["optimizer_state"])
            _restore_rng(checkpoint["rng"], generator)
            start_epoch = checkpoint["epoch"] + 1
            best_loss = float(checkpoint["best_validation_loss"])
            best_epoch = int(checkpoint["best_epoch"])
            print(f"Resuming {run_dir.name} at epoch {start_epoch}", flush=True)
        elif history_path.exists():
            raise SystemExit(f"{history_path} exists without a resumable checkpoint.")

        model.to(torch.device("cpu"))
        for epoch in range(start_epoch, epochs + 1):
            started = time.perf_counter()
            train_loss = _denoise_epoch(model, train_loader, optimizer, generator)
            val_loss = _paired_epoch(model, val_loader)
            elapsed = time.perf_counter() - started
            improved = val_loss < best_loss
            if improved:
                best_loss = val_loss
                best_epoch = epoch
            _append_history(
                history_path,
                {
                    "epoch": epoch,
                    "train_loss": f"{train_loss:.8f}",
                    "val_loss": f"{val_loss:.8f}",
                    "epoch_seconds": f"{elapsed:.3f}",
                    "learning_rate": "0.001",
                },
            )
            bundle = {
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "epoch": epoch,
                "best_validation_loss": best_loss,
                "best_epoch": best_epoch,
                "config": config,
                "preprocessing": PREPROCESSING,
                "rng": _capture_rng(generator),
            }
            torch.save(bundle, last_path)
            if improved:
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "epoch": epoch,
                        "best_validation_loss": best_loss,
                        "best_epoch": best_epoch,
                        "config": config,
                        "preprocessing": PREPROCESSING,
                    },
                    best_path,
                )
            remaining = elapsed * (epochs - epoch)
            print(
                f"{run_dir.name} epoch {epoch}/{epochs} train {train_loss:.6f} val {val_loss:.6f} "
                f"seconds {elapsed:.1f} estimated_remaining_seconds {remaining:.0f}",
                flush=True,
            )
    finally:
        release_run(lock)


def _denoise_epoch(model, loader, optimizer, generator):
    model.train(True)
    total_sse = 0.0
    total_pixels = 0
    for images, _labels in loader:
        images = images.to(torch.device("cpu"))
        noisy = corrupt_training_batch(images, generator=None)
        optimizer.zero_grad(set_to_none=True)
        recon = model(noisy)
        sse = torch.nn.functional.mse_loss(recon, images, reduction="sum")
        (sse / recon.numel()).backward()
        optimizer.step()
        total_sse += float(sse.detach())
        total_pixels += int(recon.numel())
    return total_sse / total_pixels


def _paired_epoch(model, loader):
    model.train(False)
    total_sse = 0.0
    total_pixels = 0
    with torch.no_grad():
        for noisy, clean in loader:
            recon = model(noisy)
            sse = torch.nn.functional.mse_loss(recon, clean, reduction="sum")
            total_sse += float(sse)
            total_pixels += int(recon.numel())
    return total_sse / total_pixels


if __name__ == "__main__":
    main()
