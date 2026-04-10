import torch
import cv2
import numpy as np
import os
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from models.unet import UNet
from utils.dataset import MedicalDeblurDataset

dataset = MedicalDeblurDataset("data", "test")
loader = DataLoader(dataset, batch_size=1, shuffle=True)

model = UNet()

def sharpen(image):
    kernel = np.array([[0,-1,0],
                       [-1,5,-1],
                       [0,-1,0]])
    
    sharp = cv2.filter2D(image, -1, kernel)
    sharp = 0.6*sharp + 0.4 * image
    sharp = np.clip(sharp, 0, 1)
    return sharp

if os.path.exists("unet_light_trained.pth"):
    model.load_state_dict(torch.load("unet_light_trained.pth"))
    model.eval()
    print("Loaded trained model")
else:
    print("Using untrained model")
    
    
blur, sharp = next(iter(loader))

output = model(blur)
output = output + blur

output = output.detach()

output = output * 0.5 + 0.5

output_np = output.squeeze().cpu().numpy()

sharp_output = sharpen(output_np)

plt.figure(figsize=(9,3))

plt.subplot(1,3,1)
plt.title("Sharp (GT)")
plt.imshow(sharp[0][0], cmap="gray")

plt.subplot(1,3,2)
plt.title("Blurred")
plt.imshow(blur[0][0], cmap="gray")

plt.subplot(1,3,3)
plt.title("U-Net Output")
plt.imshow(sharp_output, cmap="gray")

plt.show()
