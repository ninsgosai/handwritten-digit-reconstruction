"""Build the 3-4 page reference PDF from outputs/metrics.json. It does not invent metrics."""

import json
from pathlib import Path

from fpdf import FPDF

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs"
PDF_PATH = ROOT / "report.pdf"


class Report(FPDF):
    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "I", 8)
        self.cell(0, 8, f"AI-assisted reference. Not a course-compliance claim. Page {self.page_no()}", align="C")


def paragraph(pdf, text):
    pdf.set_x(pdf.l_margin)
    pdf.set_font("Helvetica", size=9)
    usable = pdf.w - pdf.l_margin - pdf.r_margin
    pdf.multi_cell(usable, 4.4, text)
    pdf.ln(1)
    pdf.set_x(pdf.l_margin)


def heading(pdf, text):
    pdf.set_x(pdf.l_margin)
    pdf.set_font("Helvetica", "B", 12)
    usable = pdf.w - pdf.l_margin - pdf.r_margin
    pdf.multi_cell(usable, 6, text)
    pdf.set_x(pdf.l_margin)


def row(pdf, cells, widths):
    pdf.set_x(pdf.l_margin)
    pdf.set_font("Helvetica", size=8)
    for text, width in zip(cells, widths):
        pdf.cell(width, 6, text, border=1)
    pdf.ln(6)
    pdf.set_x(pdf.l_margin)


def write_report():
    results = json.loads((OUTPUT / "metrics.json").read_text(encoding="utf-8"))
    models = results["models"]
    pdf = Report()
    pdf.set_auto_page_break(auto=True, margin=14)
    pdf.set_left_margin(12)
    pdf.set_right_margin(12)
    pdf.add_page()
    heading(pdf, "AI-assisted reference: MNIST autoencoders")
    paragraph(
        pdf,
        "This PDF was written by an AI coding assistant from outputs/metrics.json. "
        "It is a learning reference. It does not claim compliance with a course rule that prohibits AI. "
        "VAE was not attempted. No generation plots or VAE numbers are included.",
    )
    heading(pdf, "1. Measured comparison")
    notes = results["comparison_notes"]

    def use_case(name):
        reasons = []
        if notes["lowest_clean_mse"] == name:
            reasons.append("lowest clean MSE")
        if notes["largest_gaussian_0.5_psnr_improvement"] == name:
            reasons.append("best std 0.5 PSNR gain")
        if not reasons:
            reasons.append("not best on either measure")
        return "; ".join(reasons)

    order = [
        ("Vanilla", "vanilla_latent32"),
        ("Conv", "conv_latent16"),
        ("Denoising", "denoising_latent16"),
    ]
    widths = (26, 16, 28, 22, 90)
    row(pdf, ["Model", "Latent", "Test MSE", "Minutes", "Best use on this run"], widths)
    for label, name in order:
        record = models[name]
        row(
            pdf,
            [
                label,
                str(record["latent_dim"]),
                f"{record['clean_test_mse_per_pixel']:.4f}",
                f"{record['training_minutes']:.1f}",
                use_case(name),
            ],
            widths,
        )
    row(pdf, ["VAE", "20", "not run", "not run", "not attempted"], widths)
    paragraph(
        pdf,
        "Test MSE is the mean squared error per pixel on the official 10,000 images, using the checkpoint "
        "with the lowest validation loss. Training minutes are the sum of recorded epoch times. "
        f"Best validation losses: vanilla {models['vanilla_latent32']['best_validation_loss']:.4f} "
        f"(epoch {models['vanilla_latent32']['best_epoch']}), "
        f"conv16 {models['conv_latent16']['best_validation_loss']:.4f} "
        f"(epoch {models['conv_latent16']['best_epoch']}), "
        f"denoising {models['denoising_latent16']['best_validation_loss']:.4f} "
        f"(epoch {models['denoising_latent16']['best_epoch']}). "
        "The denoising validation loss is noisy-input to clean-target MSE, so it is not comparable to the clean losses.",
    )
    vanilla = models["vanilla_latent32"]["clean_test_mse_per_pixel"]
    conv = models["conv_latent16"]["clean_test_mse_per_pixel"]
    if conv < vanilla:
        relation = "On this split the convolutional model has the lower clean test MSE."
    elif vanilla < conv:
        relation = "On this split the vanilla model has the lower clean test MSE."
    else:
        relation = "On this split the two clean test MSE values match to the printed precision."
    paragraph(pdf, relation + " That statement is only about these MNIST checkpoints. No other dataset was evaluated.")

    pdf.add_page()
    heading(pdf, "2. Architecture")
    paragraph(
        pdf,
        "Pixels are scaled to [0, 1] by ToTensor. The official 60,000 training images are split, seed 42, "
        "into 54,000 training and 6,000 validation images. The 10,000 test images are used only after model selection. "
        "Labels are used for plots and the per-digit table, not in the loss. "
        "Adam uses learning rate 0.001, batch size 256, and 50 epochs. The loss is mean squared error per pixel, "
        "summed and divided by the number of pixels so every pixel has the same weight.",
    )
    paragraph(
        pdf,
        "Vanilla: 784-512-256-128-32, then 32-128-256-512-784. Hidden activations are ReLU, the latent layer is linear, "
        "and the output is sigmoid. The brief's decoder line starts at Dense(32); that is the latent vector, not a second layer.",
    )
    paragraph(
        pdf,
        "Convolutional encoder: 1-32-64-128 channels, kernel 3, stride 2, padding 1, with spatial sizes 28-14-7-4. "
        "The 128x4x4 map is 2048 values and is projected to 16. The diagram's Dense(128) cannot be reshaped to "
        "128x4x4, so the decoder projects 16 to 2048 and then reshapes. Transposed convolutions use output padding "
        "0, 1, and 1 to land on 7, 14, and 28. The same correction is used for latent widths 8 and 32, which reuse "
        "the data split, seed, optimizer, and 50-epoch budget. The 16-dimensional clean run is not trained twice.",
    )
    paragraph(
        pdf,
        "Denoising uses that 16-dimensional network. Each training image is independently either Gaussian with "
        "standard deviation 0.5 or salt-and-pepper with probability 0.10, each with probability 0.5. The target is clean. "
        "Validation uses one fixed mix, seed 7001: even validation rows are salt-and-pepper probability 0.10 and odd rows "
        "are Gaussian std 0.5. Evaluation Gaussian levels are standard deviations 0.3, 0.5, and 0.7. "
        "Salt-and-pepper evaluation probabilities are 0.05, 0.10, and 0.25. Shared seeded tensors are reused for every model.",
    )
    paragraph(
        pdf,
        "Latent sweep, clean test MSE: "
        + ", ".join(
            f"{name} {models[name]['clean_test_mse_per_pixel']:.4f}"
            for name in ("conv_latent8", "conv_latent16", "conv_latent32")
        )
        + ". "
        + results["storage_note"],
    )

    pdf.add_page()
    heading(pdf, "3. Denoising and latent structure")
    paragraph(
        pdf,
        "Absolute PSNR is the mean of per-image PSNR of the reconstruction against the clean image. "
        "PSNR improvement is the mean of per-image differences: restored PSNR minus noisy-input PSNR. "
        "A high absolute PSNR is not the same quantity as a large improvement. "
        "SSIM uses an 11x11 Gaussian window, sigma 1.5, K1 0.01, K2 0.03, and data_range 1.",
    )
    for name in ("vanilla_latent32", "conv_latent16", "denoising_latent16"):
        noisy = models[name]["noisy"]["gaussian_0.5"]
        paragraph(
            pdf,
            f"{name}, Gaussian std 0.5: input PSNR {noisy['input_psnr_mean_per_image_db']:.2f} dB, "
            f"restored PSNR {noisy['psnr_mean_per_image_db']:.2f} dB, "
            f"improvement {noisy['psnr_improvement_mean_per_image_db']:.2f} dB, "
            f"SSIM {noisy['ssim_mean_per_image']:.3f}.",
        )
    thresholds = results["thresholds"]
    paragraph(
        pdf,
        "Thresholds are reported separately because the brief disagrees with itself. "
        f"Rubric MSE < 0.01: vanilla {thresholds['rubric_vanilla_conv_mse_below_0.01']['vanilla']}, "
        f"conv {thresholds['rubric_vanilla_conv_mse_below_0.01']['conv']}. "
        f"Target MSE < 0.015 vanilla: {thresholds['target_vanilla_mse_below_0.015']}. "
        f"Target MSE < 0.010 conv: {thresholds['target_conv_mse_below_0.010']}. "
        f"Rubric PSNR improvement > 5 dB at Gaussian std 0.5: {thresholds['rubric_psnr_improvement_above_5db']}. "
        f"Target improvement > 20 dB: {thresholds['target_psnr_improvement_above_20db']}.",
    )
    paragraph(
        pdf,
        "PCA for the latent plots was fit on training codes only and then applied to test codes. "
        f"Two-component variance share, vanilla {results['vanilla_pca_variance_ratio']}, "
        f"conv16 {results['conv_pca_variance_ratio']}. "
        "t-SNE uses 2,000 test codes, perplexity 30, initialization pca, seed 42. "
        "Color is the digit label. Clustered colors mean those digits landed near each other in that plot; "
        "they are not a classifier accuracy.",
    )
    heading(pdf, "4. Limits")
    paragraph(
        pdf,
        "Training used 2 CPU threads. Checkpoints were chosen by validation loss only. "
        "Nothing here measures digits from another dataset, another writer, or another image size. "
        "The dimensionality ratio 784/latent_dim is not a file-size ratio. "
        "Salt-and-pepper probabilities were chosen for this reference and are not the Gaussian levels 0.3, 0.5, and 0.7. "
        "VAE, sparse regularization, Fashion-MNIST, and an interactive explorer were not run. "
        "The convolutional model is not assumed to win; the table records this run.",
    )
    pdf.output(PDF_PATH)
    count = len(pdf.pages)
    if count < 3 or count > 4:
        raise SystemExit(f"PDF is {count} pages; requested length is 3 or 4.")
    return count


if __name__ == "__main__":
    print("pages", write_report())
