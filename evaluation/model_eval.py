import os
import sys
import csv
import torch
import numpy as np
import cv2

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from torch.utils.data import DataLoader
from models.unet import UNet
from utils.dataset import MedicalDeblurDataset
from skimage.metrics import (
    peak_signal_noise_ratio,
    structural_similarity,
    mean_squared_error,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = UNet().to(device)
best_pth = os.path.join(ROOT, "unet_best.pth")
last_pth = os.path.join(ROOT, "unet_light_trained.pth")
checkpoint = best_pth if os.path.exists(best_pth) else last_pth
if not os.path.exists(checkpoint):
    raise FileNotFoundError("No trained model found. Run train_light.py first.")
model.load_state_dict(torch.load(checkpoint, map_location=device))
model.eval()
print(f"Loaded: {checkpoint}  |  Device: {device}\n")

test_dataset = MedicalDeblurDataset(os.path.join(ROOT, "data"), "test")
test_loader  = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=0)
print(f"Test set size: {len(test_dataset)} images\n")

def denorm(t):

    return (t * 0.5 + 0.5).clamp(0, 1).squeeze().cpu().numpy()

def mae(a, b):
    return float(np.mean(np.abs(a.astype(np.float64) - b.astype(np.float64))))

def edge_sharpness(img):
    
    img_u8 = (img * 255).astype(np.uint8)
    gx = cv2.Sobel(img_u8, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(img_u8, cv2.CV_64F, 0, 1, ksize=3)
    return float(np.mean(np.sqrt(gx**2 + gy**2)))

def edge_sharpness_ratio(output, blurred):
    
    es_out  = edge_sharpness(output)
    es_blur = edge_sharpness(blurred)
    return es_out / (es_blur + 1e-8)

def nrmse(gt, pred):
    
    rmse = np.sqrt(mean_squared_error(gt, pred))
    return float(rmse / (gt.max() - gt.min() + 1e-8))

def pixel_accuracy(gt, pred, tolerance=0.05):
    
    return float(np.mean(np.abs(pred - gt) <= tolerance))

def contrast_ratio(img):
    
    lo, hi = float(img.min()), float(img.max())
    return (hi - lo) / (hi + lo + 1e-8)

def signal_to_noise(img):
    
    return float(np.mean(img) / (np.std(img) + 1e-8))

def gradient_correlation(gt, pred):
    
    def grad_mag(img):
        img_u8 = (img * 255).astype(np.uint8)
        gx = cv2.Sobel(img_u8, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(img_u8, cv2.CV_64F, 0, 1, ksize=3)
        return np.sqrt(gx**2 + gy**2).flatten()

    gm_gt   = grad_mag(gt)
    gm_pred = grad_mag(pred)
    corr    = np.corrcoef(gm_gt, gm_pred)[0, 1]
    return float(np.nan_to_num(corr))

records = []

with torch.no_grad():
    for idx, (blur_t, sharp_t) in enumerate(test_loader):
        blur_t, sharp_t = blur_t.to(device), sharp_t.to(device)
        output_t = model(blur_t) + blur_t

        gt     = denorm(sharp_t)
        blr    = denorm(blur_t)
        pred   = denorm(output_t)

        psnr_pred  = peak_signal_noise_ratio(gt, pred, data_range=1.0)
        psnr_blur  = peak_signal_noise_ratio(gt, blr,  data_range=1.0)
        ssim_pred  = structural_similarity(gt, pred, data_range=1.0)
        ssim_blur  = structural_similarity(gt, blr,  data_range=1.0)
        mse_pred   = float(mean_squared_error(gt, pred))
        mse_blur   = float(mean_squared_error(gt, blr))
        mae_pred   = mae(gt, pred)
        mae_blur   = mae(gt, blr)

        delta_psnr = psnr_pred - psnr_blur  
        delta_ssim = ssim_pred - ssim_blur

        esr        = edge_sharpness_ratio(pred, blr)  
        grad_corr  = gradient_correlation(gt, pred)    

        px_acc_2  = pixel_accuracy(gt, pred, tolerance=0.02)  
        px_acc_5  = pixel_accuracy(gt, pred, tolerance=0.05)  
        px_acc_10 = pixel_accuracy(gt, pred, tolerance=0.10) 
        nrmse_val = nrmse(gt, pred)
        cr_pred   = contrast_ratio(pred)
        cr_gt     = contrast_ratio(gt)
        snr_pred  = signal_to_noise(pred)
        snr_gt    = signal_to_noise(gt)

        records.append({
            "image_idx"    : idx + 1,

            "PSNR_pred"    : round(psnr_pred,  4),
            "PSNR_blur"    : round(psnr_blur,  4),
            "ΔPSNR"        : round(delta_psnr, 4),
            "SSIM_pred"    : round(ssim_pred,  4),
            "SSIM_blur"    : round(ssim_blur,  4),
            "ΔSSIM"        : round(delta_ssim, 4),
            "MSE_pred"     : round(mse_pred,   6),
            "MSE_blur"     : round(mse_blur,   6),
            "MAE_pred"     : round(mae_pred,   6),
            "MAE_blur"     : round(mae_blur,   6),
            # Accuracy
            "PixAcc_2pct"  : round(px_acc_2,   4),
            "PixAcc_5pct"  : round(px_acc_5,   4),
            "PixAcc_10pct" : round(px_acc_10,  4),
            "NRMSE"        : round(nrmse_val,  6),
            # Perceptual
            "EdgeSharpRatio": round(esr,       4),
            "GradCorr"     : round(grad_corr,  4),
            # Signal
            "ContrastRatio_pred": round(cr_pred, 4),
            "ContrastRatio_gt"  : round(cr_gt,   4),
            "SNR_pred"     : round(snr_pred,   4),
            "SNR_gt"       : round(snr_gt,     4),
        })

        if (idx + 1) == len(test_dataset):
            print(f"  Evaluated {idx+1}/{len(test_dataset)} images...")

csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "evaluation_results.csv")
with open(csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=records[0].keys())
    writer.writeheader()
    writer.writerows(records)
print(f"\nPer-image results saved → {csv_path}")

def summarise(key):
    vals = [r[key] for r in records]
    return {
        "mean"  : round(float(np.mean(vals)),   4),
        "std"   : round(float(np.std(vals)),    4),
        "median": round(float(np.median(vals)), 4),
        "min"   : round(float(np.min(vals)),    4),
        "max"   : round(float(np.max(vals)),    4),
    }

metrics_to_summarise = [
    "PSNR_pred", "PSNR_blur", "ΔPSNR",
    "SSIM_pred", "SSIM_blur", "ΔSSIM",
    "MSE_pred",  "MAE_pred",
    "PixAcc_2pct", "PixAcc_5pct", "PixAcc_10pct",
    "NRMSE",
    "EdgeSharpRatio", "GradCorr",
    "ContrastRatio_pred", "SNR_pred",
]

col_w = 22
val_w = 10

header = f"{'Metric':<{col_w}} {'Mean':>{val_w}} {'Std':>{val_w}} {'Median':>{val_w}} {'Min':>{val_w}} {'Max':>{val_w}}"
divider = "─" * len(header)

print(f"\n{'═'*len(header)}")
print(f"  MODEL EVALUATION SUMMARY  —  {len(records)} test images")
print(f"{'═'*len(header)}")
print(header)
print(divider)

sections = {
    "Fidelity":
        ["PSNR_pred", "PSNR_blur", "ΔPSNR", "SSIM_pred", "SSIM_blur", "ΔSSIM",
         "MSE_pred", "MAE_pred"],
    "Accuracy":
        ["PixAcc_2pct", "PixAcc_5pct", "PixAcc_10pct", "NRMSE"],
    "Perceptual":
        ["EdgeSharpRatio", "GradCorr"],
    "Signal Quality":
        ["ContrastRatio_pred", "SNR_pred"],
}

for section, keys in sections.items():
    print(f"\n  [{section}]")
    for k in keys:
        s = summarise(k)
        print(f"  {k:<{col_w}} {s['mean']:>{val_w}} {s['std']:>{val_w}} "
              f"{s['median']:>{val_w}} {s['min']:>{val_w}} {s['max']:>{val_w}}")

print(f"\n{divider}")

avg_delta_psnr = np.mean([r["ΔPSNR"] for r in records])
avg_delta_ssim = np.mean([r["ΔSSIM"] for r in records])
avg_px_acc5    = np.mean([r["PixAcc_5pct"] for r in records])
avg_esr        = np.mean([r["EdgeSharpRatio"] for r in records])
avg_gc         = np.mean([r["GradCorr"] for r in records])

print("\n  INTERPRETATION")
print(divider)
psnr_label = "IMPROVED" if avg_delta_psnr > 0 else "DEGRADED"
ssim_label = "IMPROVED" if avg_delta_ssim > 0 else "DEGRADED"
print(f"  PSNR vs blurred baseline : {avg_delta_psnr:+.2f} dB  ({psnr_label})")
print(f"  SSIM vs blurred baseline : {avg_delta_ssim:+.4f}     ({ssim_label})")
print(f"  Pixel accuracy (±5%)     : {avg_px_acc5*100:.1f}%  of pixels within 5% tolerance")
print(f"  Edge sharpness ratio     : {avg_esr:.3f}x  (>1.0 = sharpness recovered)")
print(f"  Gradient correlation     : {avg_gc:.4f}  (1.0 = perfect edge match)")
print(f"\n  Full results → {csv_path}")
print(f"{'═'*(len(header))}\n")