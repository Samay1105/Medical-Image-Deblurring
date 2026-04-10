# Medical Image Deblurring using U-Net Architecture

A deep learning pipeline for deblurring grayscale medical images (CT/MRI) using a proper encoder-decoder U-Net with skip connections, trained on synthetically degraded image pairs.

---

## Project structure

```
Medical-Image-Deblurring/
├── Blur.py                       # Synthetically blur original images
├── Split_data.py                 # Train/test split (80/20)
├── train_light.py                # Training script
├── demo.py                       # Inference and visualization
├── req.txt                       # Python dependencies
├── models/
│   └── unet.py                   # U-Net architecture with skip connections
├── utils/
│   └── dataset.py                # PyTorch dataset loader
└── evaluation/
    └── model_eval.py             # Full metrics evaluation script
```

> **Note:** The `data/` folder and model checkpoints (`.pth`) are excluded from this repository. See [Setup](#setup) for how to prepare your own dataset.

---

## How it works

### 1. Data preparation

**`Blur.py`** takes original images from `data/Original/` and applies one of five synthetic degradations at random:

| Type | Method |
|------|--------|
| Gaussian | `torchvision.transforms.GaussianBlur`, kernel 21, sigma 5-10 |
| Motion | Horizontal kernel convolution, size 15/21/25 |
| Defocus | Elliptical structuring element, size 15/21/25 |
| Noise | Additive Gaussian noise, sigma=30 |
| Combo | Motion blur + noise |

**`Split_data.py`** shuffles the dataset and copies paired (sharp, blurred) images into:
```
data/train/sharp/   data/train/blur/
data/test/sharp/    data/test/blur/
```

### 2. Dataset loader (`utils/dataset.py`)

Each image pair is loaded as grayscale, resized to 128x128, and normalized to `[-1, 1]`.

### 3. Model (`models/unet.py`)

A proper U-Net with three encoder levels, a bottleneck at 256 filters, and a mirrored decoder. Skip connections concatenate encoder feature maps into each decoder stage to preserve spatial detail. BatchNorm is applied after every convolution.

```
Input [1, 128, 128]
  -> Enc1 [32, 128, 128]  -------------------------------------------+ skip
  -> Pool -> Enc2 [64, 64, 64]  -----------------------------------+  | skip
  -> Pool -> Enc3 [128, 32, 32]  --------------------------------+ |  | skip
  -> Pool -> Bottleneck [256, 16, 16]                            | |  |
  -> Up + cat -> Dec3 [128, 32, 32]  ----------------------------+ |  |
  -> Up + cat -> Dec2 [ 64, 64, 64]  ------------------------------+  |
  -> Up + cat -> Dec1 [ 32,128,128]  ---------------------------------+
  -> Conv 1x1 -> Output [1, 128, 128]
```

A residual connection adds the blurred input back to the model output so the network only learns the correction residual.

### 4. Training (`train_light.py`)

**Loss:** `L1(pred, target) + 0.1 x EdgeLoss(pred, target)`

The edge loss uses Sobel filters to preserve structural sharpness without over-sharpening smooth regions.

**LR schedule:** `StepLR` starting at `1e-3`, halved every 10 epochs. Saves `unet_best.pth` whenever validation loss improves.

### 5. Evaluation (`evaluation/model_eval.py`)

Runs the full test set and reports:

| Category | Metrics |
|----------|---------|
| Fidelity | PSNR, SSIM, MSE, MAE vs ground truth and vs blurred baseline |
| Accuracy | Pixel accuracy at +-2%, +-5%, +-10% tolerance; NRMSE |
| Perceptual | Edge Sharpness Ratio, Gradient Correlation |
| Signal | Contrast Ratio, SNR |

Results are printed as a summary table and saved to `evaluation/evaluation_results.csv`.

---

## Setup

### Requirements

```bash
pip install -r req.txt
```

Dependencies: `torch`, `torchvision`, `opencv-python`, `numpy`, `matplotlib`, `scikit-image`

### Prepare your dataset

Place your original sharp images (`.png` / `.jpg` / `.jpeg`) in:

```
data/Original/
```

---

## Usage

```bash
# 1. Generate blurred images
python Blur.py

# 2. Split into train / test
python Split_data.py

# 3. Train the model
python train_light.py

# 4. Visualize a test sample
python demo.py

# 5. Run full evaluation
python evaluation/model_eval.py
```

---

## Training tips

- GPU is auto-detected. Training on GPU is strongly recommended for 50+ epochs.
- Increase batch size to 16 or 32 if GPU memory allows — larger batches stabilize BatchNorm.
- Adjust the edge loss coefficient (`0.1`) in `train_light.py` if output looks too soft or shows ringing artifacts.

---

## Sample output

| Sharp (GT) | Blurred | U-Net Output |
|:---:|:---:|:---:|
| *(add your screenshot here)* | *(add your screenshot here)* | *(add your screenshot here)* |

---

## License

MIT