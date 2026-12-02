"""Shared CPU training loop.

Checkpoints are written after every completed epoch. A finished run is left
in place. A live process id in RUNNING blocks a second launch of that run.
"""

import csv
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

DEVICE = torch.device("cpu")


def limit_threads():
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.set_num_threads(2)
    if torch.get_num_threads() > 2:
        raise RuntimeError(f"thread cap failed: {torch.get_num_threads()}")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _pid_alive(pid):
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def acquire_run(run_dir):
    run_dir.mkdir(parents=True, exist_ok=True)
    lock = run_dir / "RUNNING"
    if lock.exists():
        pid = int(lock.read_text(encoding="utf-8").strip() or "0")
        if _pid_alive(pid):
            raise SystemExit(f"{run_dir.name} is already training under pid {pid}")
        lock.unlink()
    lock.write_text(str(os.getpid()), encoding="utf-8")
    return lock


def release_run(lock):
    if lock.exists():
        lock.unlink()


def pixel_mse(prediction, target):
    return nn.functional.mse_loss(prediction, target, reduction="sum"), prediction.numel()


def run_epoch(model, loader, optimizer, corrupt):
    training = optimizer is not None
    model.train(training)
    total_sse = 0.0
    total_pixels = 0
    for images, _labels in loader:
        images = images.to(DEVICE)
        inputs = corrupt(images) if corrupt is not None else images
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            recon = model(inputs)
            sse, pixels = pixel_mse(recon, images)
            loss = sse / pixels
            if training:
                loss.backward()
                optimizer.step()
        total_sse += float(sse.detach())
        total_pixels += int(pixels)
    return total_sse / total_pixels


def _history_rows(path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _append_history(path, row):
    new_file = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if new_file:
            writer.writeheader()
        writer.writerow(row)
        handle.flush()
        os.fsync(handle.fileno())


def _capture_rng(loader_generator):
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if loader_generator is not None:
        state["loader"] = loader_generator.get_state()
    return state


def _restore_rng(state, loader_generator):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if loader_generator is not None and "loader" in state:
        loader_generator.set_state(state["loader"])


def train_model(
    model,
    run_dir,
    train_loader,
    val_loader,
    loader_generator,
    epochs,
    seed,
    config,
    preprocessing,
    corrupt=None,
):
    limit_threads()
    if DEVICE.type != "cpu":
        raise RuntimeError(DEVICE)
    run_dir = Path(run_dir)
    lock = acquire_run(run_dir)
    history_path = run_dir / "history.csv"
    last_path = run_dir / "last.pt"
    best_path = run_dir / "best.pt"
    try:
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        start_epoch = 1
        best_loss = float("inf")
        best_epoch = 0
        if last_path.exists():
            checkpoint = torch.load(last_path, map_location=DEVICE, weights_only=False)
            if checkpoint["config"] != config:
                raise SystemExit(f"Refusing to overwrite a different completed or partial run in {run_dir}")
            rows = _history_rows(history_path)
            if len(rows) != checkpoint["epoch"]:
                raise SystemExit(
                    f"History has {len(rows)} rows but the checkpoint finished epoch {checkpoint['epoch']}"
                )
            if checkpoint["epoch"] >= epochs:
                print(f"{run_dir.name} already has {epochs} epochs. Checkpoints were left unchanged.", flush=True)
                return
            model.load_state_dict(checkpoint["model_state"])
            optimizer.load_state_dict(checkpoint["optimizer_state"])
            _restore_rng(checkpoint["rng"], loader_generator)
            start_epoch = checkpoint["epoch"] + 1
            best_loss = float(checkpoint["best_validation_loss"])
            best_epoch = int(checkpoint["best_epoch"])
            print(f"Resuming {run_dir.name} at epoch {start_epoch}", flush=True)
        elif history_path.exists():
            raise SystemExit(f"{history_path} exists without a resumable checkpoint. Nothing was overwritten.")

        model.to(DEVICE)
        for epoch in range(start_epoch, epochs + 1):
            started = time.perf_counter()
            train_loss = run_epoch(model, train_loader, optimizer, corrupt)
            val_loss = run_epoch(model, val_loader, None, corrupt)
            elapsed = time.perf_counter() - started
            improved = val_loss < best_loss
            if improved:
                best_loss = val_loss
                best_epoch = epoch
            row = {
                "epoch": epoch,
                "train_loss": f"{train_loss:.8f}",
                "val_loss": f"{val_loss:.8f}",
                "epoch_seconds": f"{elapsed:.3f}",
                "learning_rate": "0.001",
            }
            _append_history(history_path, row)
            bundle = {
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "epoch": epoch,
                "best_validation_loss": best_loss,
                "best_epoch": best_epoch,
                "config": config,
                "preprocessing": preprocessing,
                "rng": _capture_rng(loader_generator),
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
                        "preprocessing": preprocessing,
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
