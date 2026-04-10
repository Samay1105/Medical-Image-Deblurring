import os
import glob
import random
import cv2
import numpy as np
from PIL import Image
from torchvision import transforms

input_folder = "data/Original"
blur_folder = "data/Blurred"

os.makedirs(blur_folder, exist_ok=True)

image_paths = glob.glob(os.path.join(input_folder, "*"))
image_paths = [p for p in image_paths if p.lower().endswith((".png", ".jpg", ".jpeg"))]

gaussian = transforms.GaussianBlur(kernel_size=21, sigma=(5,10))

def motion_blur(image):
    size = random.choice([15,21,25])
    kernel = np.zeros((size, size))
    kernel[int((size-1)/2), :] = np.ones(size)
    kernel = kernel / size
    return cv2.filter2D(image, -1, kernel)

def defocus_blur(image):
    ksize = random.choice([15,21,25])
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(ksize,ksize))
    kernel = kernel / kernel.sum()
    return cv2.filter2D(image,-1,kernel)

def add_noise(image):
    noise = np.random.normal(0, 30, image.shape)
    noisy = image + noise
    noisy = np.clip(noisy,0,255)
    return noisy.astype(np.uint8)

for path in image_paths:

    filename = os.path.basename(path)
    blur_path = os.path.join(blur_folder, filename)

    if os.path.exists(blur_path):
        print(f"Skipping {filename}")
        continue

    img = Image.open(path).convert("L")
    img_np = np.array(img)

    blur_type = random.choice(["gaussian","motion","defocus","noise","combo"])

    if blur_type == "gaussian":
        blurred = gaussian(img)
        blurred = np.array(blurred)

    elif blur_type == "motion":
        blurred = motion_blur(img_np)

    elif blur_type == "defocus":
        blurred = defocus_blur(img_np)
        
    elif blur_type == "combo":
        temp = motion_blur(img_np)
        blurred = add_noise(temp)

    else:
        blurred = add_noise(img_np)

    Image.fromarray(blurred).convert("L").save(blur_path)

print("Done generating blurred dataset")