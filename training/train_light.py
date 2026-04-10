import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from models.unet import UNet
from utils.dataset import MedicalDeblurDataset
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

device = torch.device("cpu")

train_dataset = MedicalDeblurDataset("data", "train")

train_loader = DataLoader(
    train_dataset,
    batch_size=8,
    shuffle=True,
    num_workers=0
)

model = UNet().to(device)

l1_loss = nn.L1Loss()

def edge_loss(pred, target):
    sobel_x = torch.tensor([[1,0,-1],[2,0,-2],[1,0,-1]], dtype=torch.float32).to(pred.device)
    sobel_y = torch.tensor([[1,2,1],[0,0,0],[-1,-2,-1]], dtype=torch.float32).to(pred.device)

    sobel_x = sobel_x.view(1,1,3,3)
    sobel_y = sobel_y.view(1,1,3,3)

    pred_dx = F.conv2d(pred, sobel_x, padding=1)
    pred_dy = F.conv2d(pred, sobel_y, padding=1)

    target_dx = F.conv2d(target, sobel_x, padding=1)
    target_dy = F.conv2d(target, sobel_y, padding=1)

    loss_x = torch.abs(pred_dx - target_dx)
    loss_y = torch.abs(pred_dy - target_dy)

    return torch.mean(loss_x + loss_y)

def combined_loss(pred, target):
    return l1_loss(pred, target) + 0.2 * edge_loss(pred, target)
optimizer = torch.optim.Adam(model.parameters(), lr=0.00005)

epochs = 3

if os.path.exists("unet_light_trained.pth"):
    model.load_state_dict(torch.load("unet_light_trained.pth"))
    print("Resuming training from saved model...")

for epoch in range(epochs):
    epoch_loss = 0
    for blur, sharp in train_loader:
        blur, sharp = blur.to(device), sharp.to(device)

        output = model(blur)
        output = output + blur
        loss = combined_loss(output, sharp)
        output_np = output.detach().cpu().numpy()
        sharp_np = sharp.detach().cpu().numpy()

        psnr = peak_signal_noise_ratio(sharp_np, output_np, data_range=1)
        ssim = structural_similarity(sharp_np[0][0], output_np[0][0], data_range=1)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()
        
    print(f"Epoch {epoch+1}/{epochs} | Loss: {epoch_loss/len(train_loader):.4f} | PSNR: {psnr:.2f} | SSIM: {ssim:.4f}")

torch.save(model.state_dict(), "unet_light_trained.pth")
print("Model saved as unet_light_trained.pth")
