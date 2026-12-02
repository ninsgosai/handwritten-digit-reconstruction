# Handwritten Digit Reconstruction

This folder is an AI-assisted reference. It does not claim compliance with a course rule that prohibits AI.

The measured sample outputs are filled in after `evaluate.py` writes `outputs/metrics.json`. Until that file exists, do not treat any loss number in another document as a result of this run.

## Setup

The virtual environment is outside this folder. CPU wheels are required. Do not install these packages into another assignment environment.

```powershell
py -3 -m venv D:\AfterQuery\venvs\ninad_a5_ae
D:\AfterQuery\venvs\ninad_a5_ae\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
D:\AfterQuery\venvs\ninad_a5_ae\Scripts\python.exe -m pip install -r D:\AfterQuery\Handwritten_Digit_Reconstruction\requirements.txt
```

MNIST is downloaded to `%USERPROFILE%\.cache\mnist`, not into this folder. `ToTensor` scales pixels to `[0, 1]`. The official 60,000 training images are split with seed 42 into 54,000 training and 6,000 validation images. The official 10,000 test images are reserved for evaluation. Labels are not used in the loss.

## Training

Run one script at a time from this folder. Each script forces CPU and 2 threads. A `RUNNING` file stops a second launch of the same run. After every epoch the script appends `history.csv` and writes `last.pt`. A separate `best.pt` is replaced only when validation loss improves. A finished 50-epoch run is left unchanged.

```powershell
$env:CUDA_VISIBLE_DEVICES=''
$env:OMP_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
$py = "D:\AfterQuery\venvs\ninad_a5_ae\Scripts\python.exe"
& $py train_vanilla.py
& $py train_conv.py --latent-dim 16
& $py train_denoising.py
& $py train_conv.py --latent-dim 8
& $py train_conv.py --latent-dim 32
```

Resume is the same command. `last.pt` stores the model, optimizer, epoch, best validation loss, configuration, preprocessing description, and Python, NumPy, torch, and loader RNG states.

The first vanilla epoch measured 10.1 seconds, so the remaining 49 vanilla epochs were estimated at about 8 minutes. That run then finished 50 epochs. The first convolutional latent-16 epoch measured 30.4 seconds, so that 50-epoch run was estimated at about 25 minutes. Denoising and the other latent widths are timed the same way in their own logs. A vanilla epoch time is not a promise for a convolutional epoch.

## Evaluation, report, and notebook

```powershell
& $py evaluate.py
& $py report_pdf.py
```

`evaluate.py` reloads `best.pt` for each finished run. `evaluate_visualize.ipynb` only reads the saved metrics and figures. Open it in the editor. This environment does not need a Jupyter install to regenerate the report.

## Architecture notes

The vanilla decoder does not add a second Dense(32). The latent vector is already 32 units.

The convolutional diagram's Dense(128) cannot fill a 128×4×4 map. The decoder projects the latent vector to 2048 values, then reshapes. Output padding on the three transposed convolutions is 0, 1, and 1 so the spatial sizes are 4→7→14→28.

Denoising training picks, for each image, Gaussian noise with standard deviation 0.5 or salt-and-pepper with probability 0.10, each with probability 0.5. Those two numbers are not interchangeable. Evaluation Gaussian levels are standard deviations 0.3, 0.5, and 0.7. Salt-and-pepper evaluation probabilities are 0.05, 0.10, and 0.25. The same seeded corruptions are reused for every model.

VAE was not attempted.

## Measured sample

These numbers are from the completed CPU run. Test MSE is the mean squared error per pixel on the official 10,000 images. The checkpoint is the one with the lowest validation loss. Minutes are the sum of epoch times.

| Model | Latent | Clean test MSE | Minutes | Best use on this run |
| --- | ---: | ---: | ---: | --- |
| Vanilla | 32 | 0.0070 | 9.1 | not the best clean MSE or Gaussian-std-0.5 gain |
| Conv | 16 | 0.0069 | 25.4 | lowest clean test MSE of the three required models |
| Denoising | 16 | 0.0078 | 20.6 | largest PSNR improvement at Gaussian std 0.5 |
| VAE | 20 | not run | not run | not attempted |

The convolutional clean test MSE is lower than the vanilla MSE on this split. The gap is 0.006886 versus 0.006957. That is not a result about images outside MNIST.

Gaussian std 0.5, mean per-image PSNR:

| Model | Noisy input | Reconstruction | Improvement |
| --- | ---: | ---: | ---: |
| Vanilla | 9.38 dB | 10.54 dB | 1.17 dB |
| Conv | 9.38 dB | 9.96 dB | 0.58 dB |
| Denoising | 9.38 dB | 19.47 dB | 10.09 dB |

The denoising improvement is above the rubric threshold of 5 dB and below the target-section threshold of 20 dB. Vanilla and the clean convolutional model do not pass the 5 dB rubric on this corruption. Absolute PSNR and PSNR improvement are different quantities.

Clean test MSE also meets the rubric line below 0.01 and the target lines below 0.015 for vanilla and below 0.010 for the convolutional model.

Latent sweep, same settings, clean test MSE: latent 8 is 0.0145, latent 16 is 0.0069, latent 32 is 0.0033. The ratio 784/latent dimension is not a file-size ratio. A float32 code uses `latent_dim * 4` bytes, while an 8-bit image is 784 bytes.

`report_pdf.py` is the editable report source. It rebuilds `report.pdf` from `outputs/metrics.json`.
