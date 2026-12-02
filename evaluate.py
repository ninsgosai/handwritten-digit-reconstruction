"""Evaluate saved checkpoints and write the figures. This script does not train."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from model_conv import ConvAutoencoder
from model_denoising import DenoisingAutoencoder
from model_vanilla import VanillaAutoencoder
from preprocess import (
    GAUSSIAN_STD_EVAL,
    SALT_PEPPER_PROB_EVAL,
    collect_images,
    fixed_corruption,
    load_splits,
)

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs"
FIGURES = OUTPUT / "figures"
DEVICE = torch.device("cpu")
DIGIT_NAMES = [str(digit) for digit in range(10)]


def limit_cpu():
    torch.set_num_threads(2)


def load_best(path, model):
    checkpoint = torch.load(path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint


def batched_apply(model, images, batch_size=256):
    outputs = []
    with torch.no_grad():
        for start in range(0, images.size(0), batch_size):
            outputs.append(model(images[start : start + batch_size]))
    return torch.cat(outputs)


def encode_all(model, images, batch_size=256):
    pieces = []
    with torch.no_grad():
        for start in range(0, images.size(0), batch_size):
            pieces.append(model.encode(images[start : start + batch_size]).cpu())
    return torch.cat(pieces)


def global_mse(prediction, target):
    return float(torch.nn.functional.mse_loss(prediction, target, reduction="mean"))


def per_image_mse(prediction, target):
    return (prediction - target).square().mean(dim=(1, 2, 3))


def per_image_psnr(prediction, target):
    mse = per_image_mse(prediction, target).clamp_min(1e-12)
    return 10.0 * torch.log10(1.0 / mse)


def gaussian_window(window_size=11, sigma=1.5):
    coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
    kernel = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    kernel = kernel / kernel.sum()
    window = torch.outer(kernel, kernel)
    window = window / window.sum()
    return window.view(1, 1, window_size, window_size)


def per_image_ssim(prediction, target, data_range=1.0):
    """Mean SSIM over an 11x11 Gaussian window. Constants are the Wang defaults for data_range."""
    window = gaussian_window().to(prediction.device)
    pad = window.shape[-1] // 2
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    def stats(left, right):
        left = torch.nn.functional.pad(left, (pad, pad, pad, pad), mode="reflect")
        right = torch.nn.functional.pad(right, (pad, pad, pad, pad), mode="reflect")
        mu_x = torch.nn.functional.conv2d(left, window)
        mu_y = torch.nn.functional.conv2d(right, window)
        sigma_x = torch.nn.functional.conv2d(left * left, window) - mu_x.square()
        sigma_y = torch.nn.functional.conv2d(right * right, window) - mu_y.square()
        sigma_xy = torch.nn.functional.conv2d(left * right, window) - mu_x * mu_y
        return mu_x, mu_y, sigma_x, sigma_y, sigma_xy

    mu_x, mu_y, sigma_x, sigma_y, sigma_xy = stats(prediction, target)
    numerator = (2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)
    denominator = (mu_x.square() + mu_y.square() + c1) * (sigma_x + sigma_y + c2)
    score = numerator / denominator
    return score.mean(dim=(1, 2, 3))


def summarize_pair(prediction, target, reference=None):
    mse = per_image_mse(prediction, target)
    psnr = per_image_psnr(prediction, target)
    ssim = per_image_ssim(prediction, target)
    result = {
        "mse_per_pixel": float(mse.mean()),
        "psnr_mean_per_image_db": float(psnr.mean()),
        "ssim_mean_per_image": float(ssim.mean()),
    }
    if reference is not None:
        reference_psnr = per_image_psnr(reference, target)
        result["input_psnr_mean_per_image_db"] = float(reference_psnr.mean())
        result["psnr_improvement_mean_per_image_db"] = float((psnr - reference_psnr).mean())
        result["input_ssim_mean_per_image"] = float(per_image_ssim(reference, target).mean())
    return result


def save_fig(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / name, dpi=140, bbox_inches="tight")
    plt.close(fig)


def grid(images, title, path, cols=10):
    count = images.size(0)
    rows = int(np.ceil(count / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols, rows))
    for index, axis in enumerate(np.ravel(axes)):
        axis.axis("off")
        if index < count:
            axis.imshow(images[index, 0].numpy(), cmap="gray", vmin=0, vmax=1)
    fig.suptitle(title)
    fig.tight_layout()
    save_fig(fig, path)


def paired_grid(original, second, title, path, cols=10):
    count = original.size(0)
    rows = count // cols
    fig, axes = plt.subplots(rows * 2, cols, figsize=(cols, rows * 2))
    for row in range(rows):
        for col in range(cols):
            index = row * cols + col
            axes[row * 2, col].imshow(original[index, 0].numpy(), cmap="gray", vmin=0, vmax=1)
            axes[row * 2 + 1, col].imshow(second[index, 0].numpy(), cmap="gray", vmin=0, vmax=1)
            axes[row * 2, col].axis("off")
            axes[row * 2 + 1, col].axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    save_fig(fig, path)


def training_minutes(run_dir):
    frame = pd.read_csv(run_dir / "history.csv")
    return float(frame["epoch_seconds"].sum() / 60.0), frame


def shared_corruption(test_images):
    folder = OUTPUT / "shared_corruptions"
    folder.mkdir(parents=True, exist_ok=True)
    spec = {
        "gaussian_0.3": {"kind": "gaussian", "level": 0.3, "seed": 8301},
        "gaussian_0.5": {"kind": "gaussian", "level": 0.5, "seed": 8501},
        "gaussian_0.7": {"kind": "gaussian", "level": 0.7, "seed": 8701},
        "salt_pepper_0.05": {"kind": "salt_pepper", "level": 0.05, "seed": 9051},
        "salt_pepper_0.10": {"kind": "salt_pepper", "level": 0.10, "seed": 9101},
        "salt_pepper_0.25": {"kind": "salt_pepper", "level": 0.25, "seed": 9251},
    }
    tensors = {}
    for name, item in spec.items():
        kind, level, seed = item["kind"], item["level"], item["seed"]
        path = folder / f"{name}.pt"
        if path.exists():
            tensors[name] = torch.load(path, map_location=DEVICE, weights_only=True)
        else:
            tensors[name] = fixed_corruption(test_images, kind, level, seed)
            torch.save(tensors[name], path)
    (folder / "seeds.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    return tensors


def main():
    limit_cpu()
    FIGURES.mkdir(parents=True, exist_ok=True)
    _train_set, _val_set, test_set = load_splits()
    train_set, val_set, _test_again = load_splits()
    test_images, test_labels = collect_images(test_set)
    train_images, train_labels = collect_images(train_set)
    corruptions = shared_corruption(test_images)
    index_path = OUTPUT / "figure_indices.npy"
    if index_path.exists():
        figure_index = np.load(index_path)
    else:
        figure_index = np.random.default_rng(123).choice(len(test_images), size=100, replace=False)
        np.save(index_path, figure_index)
    figure_index = torch.tensor(figure_index, dtype=torch.long)

    specs = {
        "vanilla_latent32": VanillaAutoencoder(),
        "conv_latent8": ConvAutoencoder(8),
        "conv_latent16": ConvAutoencoder(16),
        "conv_latent32": ConvAutoencoder(32),
        "denoising_latent16": DenoisingAutoencoder(),
    }
    loaded = {}
    clean_recon = {}
    histories = {}
    for name, model in specs.items():
        model, checkpoint = load_best(OUTPUT / name / "best.pt", model)
        loaded[name] = (model, checkpoint)
        clean_recon[name] = batched_apply(model, test_images)
        minutes, frame = training_minutes(OUTPUT / name)
        histories[name] = frame
        print(name, "clean mse", round(global_mse(clean_recon[name], test_images), 6), "minutes", round(minutes, 2), flush=True)

    results = {"models": {}, "vae": "not attempted", "ai_assisted": True}
    for name, (model, checkpoint) in loaded.items():
        minutes, _frame = training_minutes(OUTPUT / name)
        record = {
            "latent_dim": int(checkpoint["config"]["latent_dim"]),
            "best_epoch": int(checkpoint["best_epoch"]),
            "best_validation_loss": float(checkpoint["best_validation_loss"]),
            "training_minutes": minutes,
            "clean_test_mse_per_pixel": global_mse(clean_recon[name], test_images),
            "clean_test_psnr_mean_per_image_db": float(per_image_psnr(clean_recon[name], test_images).mean()),
            "clean_test_ssim_mean_per_image": float(per_image_ssim(clean_recon[name], test_images).mean()),
            "per_digit_clean_mse": {},
            "noisy": {},
        }
        for digit in range(10):
            mask = test_labels == digit
            record["per_digit_clean_mse"][str(digit)] = global_mse(clean_recon[name][mask], test_images[mask])
        for corruption_name, noisy in corruptions.items():
            restored = batched_apply(model, noisy)
            record["noisy"][corruption_name] = summarize_pair(restored, test_images, noisy)
            record["noisy"][corruption_name]["restored_for_figures"] = corruption_name == "gaussian_0.5" or corruption_name in {
                "gaussian_0.3",
                "gaussian_0.7",
                "salt_pepper_0.10",
                "salt_pepper_0.05",
                "salt_pepper_0.25",
            }
        results["models"][name] = record

    # Drop the bulky flag before saving. Reconstructions needed for figures stay in memory.
    serializable = json.loads(json.dumps(results))
    for record in serializable["models"].values():
        for item in record["noisy"].values():
            item.pop("restored_for_figures", None)

    examples = figure_index
    grid(test_images[examples[:16]], "MNIST test images", "mnist_samples.png", cols=8)
    grid_pair_count = 8
    sample = examples[:grid_pair_count]
    paired_grid(
        test_images[sample],
        corruptions["gaussian_0.5"][sample],
        "Original (top) and Gaussian noise with std 0.5 (bottom)",
        "original_vs_gaussian.png",
        cols=8,
    )
    paired_grid(
        test_images[sample],
        corruptions["salt_pepper_0.10"][sample],
        "Original (top) and salt-and-pepper probability 0.10 (bottom)",
        "original_vs_salt_pepper.png",
        cols=8,
    )
    paired_grid(
        test_images[examples],
        clean_recon["vanilla_latent32"][examples],
        "Vanilla latent 32: original row, then reconstruction",
        "vanilla_reconstruction.png",
    )
    paired_grid(
        test_images[examples],
        clean_recon["conv_latent16"][examples],
        "Convolutional latent 16: original row, then reconstruction",
        "conv_reconstruction.png",
    )
    paired_grid(
        corruptions["gaussian_0.5"][examples],
        batched_apply(loaded["denoising_latent16"][0], corruptions["gaussian_0.5"])[examples],
        "Denoising model, corruption = Gaussian std 0.5. Top: noisy. Bottom: denoised.",
        "denoising_reconstruction.png",
    )

    heat_models = ["vanilla_latent32", "conv_latent16", "denoising_latent16"]
    heat = np.array(
        [[results["models"][name]["per_digit_clean_mse"][str(digit)] for digit in range(10)] for name in heat_models]
    )
    fig, axis = plt.subplots(figsize=(10, 3.2))
    image = axis.imshow(heat, cmap="magma")
    axis.set_xticks(range(10), DIGIT_NAMES)
    axis.set_yticks(range(len(heat_models)), heat_models)
    axis.set_xlabel("Digit")
    axis.set_title("Clean-input test MSE per digit")
    for row in range(heat.shape[0]):
        for col in range(heat.shape[1]):
            axis.text(col, row, f"{heat[row, col]:.4f}", ha="center", va="center", color="white", fontsize=7)
    fig.colorbar(image, ax=axis, label="MSE per pixel")
    save_fig(fig, "per_digit_error_heatmap.png")

    fig, axis = plt.subplots(figsize=(8, 4.5))
    for name, frame in histories.items():
        axis.plot(frame["epoch"], frame["train_loss"], label=f"{name} train")
        axis.plot(frame["epoch"], frame["val_loss"], linestyle="--", label=f"{name} val")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("MSE per pixel")
    axis.set_title("Training and validation loss")
    axis.legend(fontsize=7, ncol=2)
    save_fig(fig, "loss_curves.png")

    def latent_figure(model_name, filename):
        model = loaded[model_name][0]
        train_code = encode_all(model, train_images).numpy()
        test_code = encode_all(model, test_images).numpy()
        pca = PCA(n_components=2, random_state=42)
        pca.fit(train_code)
        projected = pca.transform(test_code)
        subset = np.random.default_rng(42).choice(len(test_code), size=2000, replace=False)
        embedding = TSNE(n_components=2, perplexity=30, init="pca", random_state=42).fit_transform(test_code[subset])
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
        scatter = axes[0].scatter(projected[:, 0], projected[:, 1], c=test_labels.numpy(), cmap="tab10", s=4)
        axes[0].set_title("PCA fit on training codes, test codes transformed")
        axes[0].set_xlabel("PC1")
        axes[0].set_ylabel("PC2")
        axes[1].scatter(embedding[:, 0], embedding[:, 1], c=test_labels.numpy()[subset], cmap="tab10", s=6)
        axes[1].set_title("t-SNE on 2,000 test codes, seed 42")
        axes[1].set_xlabel("t-SNE 1")
        axes[1].set_ylabel("t-SNE 2")
        fig.colorbar(scatter, ax=axes, fraction=0.046, label="Digit")
        fig.suptitle(model_name)
        save_fig(fig, filename)
        return pca.explained_variance_ratio_.tolist()

    results["vanilla_pca_variance_ratio"] = latent_figure("vanilla_latent32", "vanilla_latent_pca_tsne.png")
    results["conv_pca_variance_ratio"] = latent_figure("conv_latent16", "conv_latent_pca_tsne.png")

    conv_model = loaded["conv_latent16"][0]
    filters = conv_model.encoder_conv[0].weight.detach().cpu()
    fig, axes = plt.subplots(4, 8, figsize=(8, 4))
    for index, axis in enumerate(np.ravel(axes)):
        axis.imshow(filters[index, 0].numpy(), cmap="gray")
        axis.axis("off")
    fig.suptitle("First convolutional layer, 32 filters of size 3x3")
    save_fig(fig, "conv_filters.png")

    example = test_images[examples[:1]]
    maps = conv_model.feature_maps(example)
    fig, axes = plt.subplots(3, 8, figsize=(10, 4))
    for row, feature in enumerate(maps):
        for col in range(8):
            axes[row, col].imshow(feature[0, col].detach().cpu().numpy(), cmap="magma")
            axes[row, col].axis("off")
        axes[row, 0].text(
            -0.15,
            0.5,
            str(tuple(feature.shape[1:])),
            transform=axes[row, 0].transAxes,
            va="center",
            ha="right",
            fontsize=7,
            clip_on=False,
        )
    fig.suptitle("Encoder feature maps for one test digit, first 8 channels of each stage")
    save_fig(fig, "encoder_feature_maps.png")

    denoiser = loaded["denoising_latent16"][0]
    fig, axes = plt.subplots(3, 8, figsize=(10, 4))
    show = examples[:8]
    for row, level in enumerate(GAUSSIAN_STD_EVAL):
        key = f"gaussian_{level}"
        restored = batched_apply(denoiser, corruptions[key])
        for col in range(8):
            index = show[col]
            panel = torch.cat([corruptions[key][index], restored[index]], dim=2)
            axes[row, col].imshow(panel[0].numpy(), cmap="gray", vmin=0, vmax=1)
            axes[row, col].axis("off")
        axes[row, 0].text(
            -0.08, 0.5, f"std {level}", transform=axes[row, 0].transAxes, va="center", ha="right", fontsize=8, clip_on=False
        )
    fig.suptitle("Gaussian denoising. Each cell is noisy input beside the denoised image.")
    save_fig(fig, "gaussian_denoising_levels.png")

    fig, axes = plt.subplots(3, 8, figsize=(10, 4))
    for row, level in enumerate(SALT_PEPPER_PROB_EVAL):
        key = f"salt_pepper_{level:.2f}"
        restored = batched_apply(denoiser, corruptions[key])
        for col in range(8):
            index = show[col]
            panel = torch.cat([corruptions[key][index], restored[index]], dim=2)
            axes[row, col].imshow(panel[0].numpy(), cmap="gray", vmin=0, vmax=1)
            axes[row, col].axis("off")
        axes[row, 0].text(
            -0.08, 0.5, f"p {level:.2f}", transform=axes[row, 0].transAxes, va="center", ha="right", fontsize=8, clip_on=False
        )
    fig.suptitle("Salt-and-pepper denoising. Probability is not a Gaussian std. Noisy beside denoised.")
    save_fig(fig, "salt_pepper_denoising.png")

    compare_names = ["vanilla_latent32", "conv_latent16", "denoising_latent16"]
    conditions = list(corruptions)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    x = np.arange(len(conditions))
    width = 0.25
    for offset, name in enumerate(compare_names):
        absolute = [results["models"][name]["noisy"][key]["psnr_mean_per_image_db"] for key in conditions]
        improvement = [results["models"][name]["noisy"][key]["psnr_improvement_mean_per_image_db"] for key in conditions]
        axes[0].bar(x + (offset - 1) * width, absolute, width=width, label=name)
        axes[1].bar(x + (offset - 1) * width, improvement, width=width, label=name)
    axes[0].set_title("Absolute PSNR of the reconstruction (dB)")
    axes[1].set_title("PSNR improvement over the noisy input (dB)")
    for axis in axes:
        axis.set_xticks(x, conditions, rotation=45, ha="right", fontsize=7)
        axis.legend(fontsize=7)
        axis.set_ylabel("dB")
    fig.tight_layout()
    save_fig(fig, "psnr_comparison.png")

    fig, axis = plt.subplots(figsize=(10, 4.2))
    for offset, name in enumerate(compare_names):
        values = [results["models"][name]["noisy"][key]["ssim_mean_per_image"] for key in conditions]
        axis.bar(x + (offset - 1) * width, values, width=width, label=name)
    axis.set_xticks(x, conditions, rotation=45, ha="right", fontsize=7)
    axis.set_ylabel("Mean per-image SSIM")
    axis.set_title("Absolute SSIM of reconstructions from corrupted inputs")
    axis.legend(fontsize=7)
    fig.tight_layout()
    save_fig(fig, "ssim_comparison.png")

    compression_names = ["conv_latent8", "conv_latent16", "conv_latent32", "vanilla_latent32"]
    ratios = [784 / results["models"][name]["latent_dim"] for name in compression_names]
    losses = [results["models"][name]["clean_test_mse_per_pixel"] for name in compression_names]
    fig, axis = plt.subplots(figsize=(6.5, 4))
    axis.scatter(ratios, losses)
    for name, ratio, loss in zip(compression_names, ratios, losses):
        axis.annotate(name, (ratio, loss), fontsize=7)
    axis.set_xlabel("Dimensionality ratio 784 / latent dimension")
    axis.set_ylabel("Clean test MSE per pixel")
    axis.set_title("Dimensionality ratio, not file-size compression")
    save_fig(fig, "compression_vs_mse.png")

    use_case = {}
    clean_order = sorted(compare_names, key=lambda name: results["models"][name]["clean_test_mse_per_pixel"])
    use_case["lowest_clean_mse"] = clean_order[0]
    denoise_gain = {
        name: results["models"][name]["noisy"]["gaussian_0.5"]["psnr_improvement_mean_per_image_db"]
        for name in compare_names
    }
    use_case["largest_gaussian_0.5_psnr_improvement"] = max(denoise_gain, key=denoise_gain.get)
    results["comparison_notes"] = use_case
    results["thresholds"] = {
        "rubric_vanilla_conv_mse_below_0.01": {
            "vanilla": results["models"]["vanilla_latent32"]["clean_test_mse_per_pixel"] < 0.01,
            "conv": results["models"]["conv_latent16"]["clean_test_mse_per_pixel"] < 0.01,
        },
        "target_vanilla_mse_below_0.015": results["models"]["vanilla_latent32"]["clean_test_mse_per_pixel"] < 0.015,
        "target_conv_mse_below_0.010": results["models"]["conv_latent16"]["clean_test_mse_per_pixel"] < 0.010,
        "rubric_psnr_improvement_above_5db": {
            name: results["models"][name]["noisy"]["gaussian_0.5"]["psnr_improvement_mean_per_image_db"] > 5
            for name in compare_names
        },
        "target_psnr_improvement_above_20db": {
            name: results["models"][name]["noisy"]["gaussian_0.5"]["psnr_improvement_mean_per_image_db"] > 20
            for name in compare_names
        },
    }
    results["storage_note"] = (
        "784/latent_dim counts dimensions. A float32 latent uses latent_dim * 4 bytes. "
        "An 8-bit image uses 784 bytes. Those are different compression measures."
    )
    results["ssim_definition"] = "11x11 Gaussian window, sigma 1.5, K1 0.01, K2 0.03, data_range 1, per image then mean"
    serializable = json.loads(json.dumps({key: value for key, value in results.items()}))
    for record in serializable["models"].values():
        for item in record["noisy"].values():
            item.pop("restored_for_figures", None)
    (OUTPUT / "metrics.json").write_text(json.dumps(serializable, indent=2), encoding="utf-8")
    print("wrote metrics and figures", flush=True)


if __name__ == "__main__":
    main()
